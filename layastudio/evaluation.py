"""Scoring a model on a dataset's test split, the cached base-model baseline, and
interleaved latency timing.
"""

import hashlib
import time

from .core import WORKSPACE, check_id, now, read_json, resolve_model_ref, slugify, write_json
from .data import load_dataset
from .stats import metrics, percentile, probabilities


def evaluate(model_ref, dataset_id, emit, workspace=WORKSPACE, split="test"):
    import warnings

    from . import runtime

    questions, rows, meta = load_dataset(dataset_id, workspace)
    rows = [r for r in rows if r["split"] == split]
    if not rows:
        raise ValueError(f"Dataset {dataset_id} has no {split} rows")
    model_dir = resolve_model_ref(model_ref, workspace)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        agent = runtime.load_agent(model_dir, batch_size=16)
    notes = [str(w.message) for w in caught]
    first = rows[0]
    for _ in range(3):
        agent.predict(first["state"], {q: questions[q] for q in first["targets"]})
    records, latencies = [], []
    started = time.perf_counter()
    for i, row in enumerate(rows):
        qs = {q: questions[q] for q in row["targets"]}
        t0 = time.perf_counter()
        out = agent.predict(row["state"], qs)
        latencies.append((time.perf_counter() - t0) * 1000)
        for qid, target in row["targets"].items():
            records.append(
                {
                    "row": row["id"],
                    "qid": qid,
                    "p": probabilities(questions[qid], out["answers"][qid]),
                    "gold": [round(g, 4) for g in target],
                }
            )
        if i % 25 == 0 or i == len(rows) - 1:
            emit(
                "progress",
                done=i + 1,
                total=len(rows),
                model=model_ref,
                elapsed_s=round(time.perf_counter() - started, 1),
            )
    del agent
    runtime.clear_cache()
    per_question = {
        qid: metrics([r for r in records if r["qid"] == qid], qdef)
        for qid, qdef in questions.items()
        if any(r["qid"] == qid for r in records)
    }
    return {
        "model": model_ref,
        "model_dir": str(model_dir),
        "dataset": dataset_id,
        "dataset_sha256": meta.get("sha256"),
        "split": split,
        "created": now(),
        "rows": len(rows),
        "overall": metrics(records),
        "questions": per_question,
        "latency_ms": {
            "p50": percentile(latencies, 0.5),
            "p95": percentile(latencies, 0.95),
            "per_decision_mean": sum(latencies) / len(records),
        },
        "notes": notes,
        "records": records,
    }


def paired_latency(refs, dataset_id, workspace=WORKSPACE, rows=60):
    """Latency of several models measured interleaved on the same rows.

    Separate evaluation passes run minutes apart, and a Mac that has just trained for ten
    minutes is warmer and slower than one that has not; alternating models row by row makes
    the comparison fair.
    """
    from . import runtime

    questions, data, _ = load_dataset(dataset_id, workspace)
    data = [r for r in data if r["split"] == "test"][:rows]
    agents = [runtime.load_agent(resolve_model_ref(ref, workspace)) for ref in refs]
    times = [[] for _ in refs]
    for index, row in enumerate(data):
        qs = {q: questions[q] for q in row["targets"]}
        for agent, samples in zip(agents, times):
            started = time.perf_counter()
            agent.predict(row["state"], qs)
            if index >= 3:  # the first calls compile kernels (Metal, CUDA graphs)
                samples.append((time.perf_counter() - started) * 1000)
    del agents
    runtime.clear_cache()
    return {
        ref: {"p50": percentile(t, 0.5), "p95": percentile(t, 0.95), "rows": len(t)}
        for ref, t in zip(refs, times)
    }


def baseline_path(model_ref, dataset_id, workspace=WORKSPACE):
    key = hashlib.sha256(f"{model_ref}|{dataset_id}".encode()).hexdigest()[:12]
    return workspace / "evals" / f"{check_id(dataset_id)}--{slugify(model_ref)}-{key}.json"


def baseline(model_ref, dataset_id, emit, workspace=WORKSPACE):
    path = baseline_path(model_ref, dataset_id, workspace)
    report = read_json(path)
    if report:
        emit("log", message=f"Reusing the cached baseline evaluation of {model_ref}")
        return report
    emit("phase", phase="baseline", message=f"Evaluating {model_ref} before fine-tuning")
    report = evaluate(model_ref, dataset_id, emit, workspace)
    write_json(path, report)
    return report
