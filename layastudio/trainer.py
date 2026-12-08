"""A training run end to end: baseline, fine-tune on this machine's backend, evaluate, compare.

The fine-tuning recipe is written once, in fine_tune(), and runs on either backend: MLX on
Apple silicon (mlx_engine.MLXBackend) or PyTorch everywhere else (torch_engine.TorchBackend).
A backend supplies only the operations whose code differs between the two:

    where                 " on <device>" for the progress message, or ""
    labels                extra fields for the info event and the summary ({} on MLX)
    tool                  how the checkpoint config names its trainer
    seed(seed)            seed the framework's own generator
    load(base_dir, hp)    build the trainable model; returns the model config
    parameter_counts()    (trainable, total)
    prepare(hp, updates, checkpoint)   optimizer, learning-rate schedule, checkpointing
    train_mode()          switch to training and reset the peak-memory counter
    begin_epoch()         clear accumulated gradients
    accumulate(items, pad_id, hp, sigma)   one microbatch's gradients; returns (loss, ce)
    update(count, max_norm)   average, clip, step; returns the gradient norm
    logits(items, pad_id) (question type, logits, target) per decision, for metrics
    snapshot() / restore(snapshot)     copy the trainable weights out, and back in
    peak_gb()             peak memory so far
    save(base_dir, out_dir, cfg, questions, provenance)   merge LoRA, write the checkpoint

Everything else - data, batching, the schedule of events, early stopping, calibration and
the record of the run - is shared, so the two backends cannot drift apart.
"""

import math
import random
import time

from .core import (
    HYPERPARAMETERS,
    WORKSPACE,
    check_id,
    hub_commit,
    now,
    read_json,
    resolve_model_ref,
    write_json,
)
from .data import class_weights, encode_items, load_dataset, make_batches
from .evaluation import baseline, baseline_path, evaluate, paired_latency
from .laya_mlx_free import laya_mlx_module
from .lora import lora_variants
from .stats import calibrate, calibrated_ece, compare, nll_at


def fine_tune(spec, hp, emit, workspace, backend):
    """Train, pick the best epoch, calibrate and save. Returns a training summary.

    Kept separate from train() so the model, optimizer state and gradients are released
    when this returns, before the fine-tuned checkpoint is reloaded for evaluation.
    """
    Tokenizer = laya_mlx_module("tokenizer").Tokenizer

    run_dir = workspace / "runs" / check_id(spec["run_id"])
    questions, rows, meta = load_dataset(spec["dataset"], workspace)
    base_dir = resolve_model_ref(spec["base_model"], workspace)
    cfg = read_json(base_dir / "rl_agent_config.json")
    tok = Tokenizer(base_dir / "tokenizer")
    random.seed(hp["seed"])
    backend.seed(hp["seed"])
    rng = random.Random(hp["seed"])

    emit(
        "phase",
        phase="prepare",
        message=f"Tokenizing and building the model{backend.where}",
    )
    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "val"]
    weights = class_weights(train_rows, questions) if hp["class_weighting"] == "balanced" else None
    val_items, _ = encode_items(tok, cfg, val_rows, questions)
    probe, skipped = encode_items(tok, cfg, train_rows, questions)
    if not probe:
        raise ValueError("No training decisions fit the model's token budget")
    cfg = backend.load(base_dir, hp)
    trainable, total = backend.parameter_counts()
    longest = max(len(it["ids"]) for it in probe)
    checkpoint = hp["grad_checkpoint"] == "on" or (
        hp["grad_checkpoint"] == "auto"
        and hp["method"] != "head"
        and hp["batch_size"] * longest > 2048
    )
    per_epoch = math.ceil(len(probe) / hp["batch_size"])
    updates = math.ceil(per_epoch / hp["grad_accum"]) * hp["epochs"]
    emit(
        "info",
        trainable_params=trainable,
        total_params=total,
        train_decisions=len(probe),
        val_decisions=len(val_items),
        skipped_decisions=skipped,
        longest_tokens=longest,
        gradient_checkpointing=checkpoint,
        updates=updates,
        hyperparameters=hp,
        **backend.labels,
    )
    backend.prepare(hp, updates, checkpoint)

    def val_metrics():
        triples = backend.logits(val_items, tok.pad_token_id)
        loss = nll_at(triples, 1.0) if triples else float("nan")
        hits = sum(int(z.argmax()) == int(t.argmax()) for _, z, t in triples)
        return loss, hits / max(1, len(triples))

    emit("phase", phase="train", message=f"Training {hp['epochs']} epochs, {updates} updates")
    backend.train_mode()
    loss0, acc0 = val_metrics()
    emit("epoch", epoch=0, val_loss=loss0, val_accuracy=acc0)
    best = {"loss": loss0, "epoch": 0, "params": backend.snapshot()}
    step, started, seen, stale, history = 0, time.perf_counter(), 0, 0, []
    for epoch in range(1, hp["epochs"] + 1):
        # upstream anneals the exploration noise from 0.4 to 0.1 across epochs
        sigma = 0.4 + (0.1 - 0.4) * ((epoch - 1) / max(1, hp["epochs"] - 1))
        items, _ = encode_items(
            tok, cfg, train_rows, questions, rng, hp["shuffle_options"], weights
        )
        batches = make_batches(items, hp["batch_size"], rng)
        count, running = 0, []
        backend.begin_epoch()
        for i, indices in enumerate(batches):
            loss, ce = backend.accumulate([items[j] for j in indices], tok.pad_token_id, hp, sigma)
            count += 1
            running += [loss, ce]
            seen += len(indices)
            if count == hp["grad_accum"] or i == len(batches) - 1:
                norm = backend.update(count, hp["max_grad_norm"])
                step += 1
                elapsed = time.perf_counter() - started
                emit(
                    "step",
                    step=step,
                    updates=updates,
                    epoch=epoch,
                    loss=sum(running[::2]) / count,
                    ce=sum(running[1::2]) / count,
                    grad_norm=norm,
                    decisions_per_s=round(seen / elapsed, 2),
                    eta_s=round((updates - step) * elapsed / step),
                    peak_gb=round(backend.peak_gb(), 2),
                )
                count, running = 0, []
        val_loss, val_acc = val_metrics()
        improved = val_loss < best["loss"] - 1e-4
        if improved:
            best, stale = {"loss": val_loss, "epoch": epoch, "params": backend.snapshot()}, 0
        else:
            stale += 1
        history.append({"epoch": epoch, "val_loss": val_loss, "val_accuracy": val_acc})
        emit("epoch", epoch=epoch, val_loss=val_loss, val_accuracy=val_acc, best=improved)
        if hp["patience"] and stale >= hp["patience"]:
            emit("log", message=f"Early stop: validation loss has not improved for {stale} epochs")
            break
    backend.restore(best["params"])
    emit("log", message=f"Kept epoch {best['epoch']} (validation loss {best['loss']:.4f})")
    seconds = time.perf_counter() - started

    emit("phase", phase="calibrate", message="Fitting temperatures on validation logits")
    triples = backend.logits(val_items, tok.pad_token_id)
    temperature, by_options, fitted = calibrate(triples, cfg)
    calibration = {
        "ece_uncalibrated": calibrated_ece(triples, [1.0, 1.0, 1.0], {}),
        "ece_calibrated": calibrated_ece(triples, temperature, by_options),
        "temperature": temperature,
        "temperature_by_options": by_options,
        "fitted_types": fitted,
    }
    emit("calibration", **calibration)

    emit("phase", phase="save", message="Merging adapters and writing the checkpoint")
    summary = {
        "run_id": spec["run_id"],
        "base_model": spec["base_model"],
        "base_revision": hub_commit(base_dir),
        "base_model_dir": str(base_dir),
        "dataset": spec["dataset"],
        "dataset_sha256": meta.get("sha256"),
        "hyperparameters": hp,
        "trainable_params": trainable,
        "total_params": total,
        "train_decisions": len(probe),
        "val_decisions": len(val_items),
        "updates": step,
        "best_epoch": best["epoch"],
        "best_val_loss": best["loss"],
        "history": history,
        "train_seconds": round(seconds, 1),
        "peak_memory_gb": round(backend.peak_gb(), 2),
        "gradient_checkpointing": checkpoint,
        "calibration": calibration,
        **backend.labels,
        "created": now(),
    }
    new_cfg = {**cfg, "temperature": temperature, "temperature_by_options": by_options}
    new_cfg["fine_tuned"] = {
        key: summary[key] for key in ("base_model", "dataset_sha256", "best_epoch", "created")
    } | {"method": hp["method"], "objective": hp["objective"], "tool": backend.tool}
    if lora_variants(hp):
        new_cfg["fine_tuned"]["lora_variants"] = lora_variants(hp)
    backend.save(base_dir, run_dir / "model", new_cfg, questions, summary)
    write_json(run_dir / "training.json", summary)
    return summary


def train(spec, emit, workspace=WORKSPACE):
    from . import runtime

    hp = {**HYPERPARAMETERS, **spec.get("hyperparameters", {})}
    if spec.get("baseline", True):
        baseline(spec["base_model"], spec["dataset"], emit, workspace)
    if runtime.backend() == "mlx":
        from .mlx_engine import fit
    else:
        from .torch_engine import fit
    fit(spec, hp, emit, workspace)
    runtime.clear_cache()

    emit("phase", phase="evaluate", message="Evaluating the fine-tuned model on the test split")
    run_dir = workspace / "runs" / spec["run_id"]
    finetuned = evaluate(f"run:{spec['run_id']}", spec["dataset"], emit, workspace)
    write_json(run_dir / "eval.json", finetuned)
    base_report = read_json(baseline_path(spec["base_model"], spec["dataset"], workspace))
    if base_report:
        comparison = compare(base_report, finetuned)
        emit("phase", phase="evaluate", message="Timing both models on the same rows")
        refs = [spec["base_model"], f"run:{spec['run_id']}"]
        comparison["latency_paired"] = paired_latency(refs, spec["dataset"], workspace)
        write_json(run_dir / "comparison.json", comparison)
    emit(
        "result",
        run_id=spec["run_id"],
        accuracy=finetuned["overall"]["accuracy"],
        baseline_accuracy=base_report["overall"]["accuracy"] if base_report else None,
    )
