"""The MLX backend: Laya's decision model with LoRA adapters on Apple silicon,
its loss, its logits, and the merged FP16 checkpoint it saves.

MLX is imported inside each function, so this module imports on machines without it.
"""

import math
import shutil
from pathlib import Path

from .core import (
    QTYPES,
    WORKSPACE,
    read_json,
    safetensors_header,
    upstream_name,
    write_json,
)
from .lora import ENCODER_LINEARS, lora_scale
from .trainer import fine_tune


def collate(items, pad_id, multiple=16):
    import mlx.core as mx
    import numpy as np

    n = len(items)
    length = max(len(it["ids"]) for it in items)
    length = ((length + multiple - 1) // multiple) * multiple
    k = max(2, max(len(it["markers"]) for it in items))
    ids = np.full((n, length), pad_id, dtype=np.int32)
    att = np.zeros((n, length), dtype=np.bool_)
    pos = np.zeros((n, k), dtype=np.int32)
    mask = np.zeros((n, k), dtype=np.bool_)
    target = np.zeros((n, k), dtype=np.float32)
    for i, it in enumerate(items):
        ids[i, : len(it["ids"])] = it["ids"]
        att[i, : len(it["ids"])] = True
        pos[i, : len(it["markers"])] = it["markers"]
        mask[i, : len(it["markers"])] = True
        target[i, : len(it["target"])] = it["target"]
    return {
        "input_ids": mx.array(ids),
        "attention_mask": mx.array(att),
        "marker_pos": mx.array(pos),
        "marker_mask": mx.array(mask),
        "qtype": mx.array(np.array([it["qtype"] for it in items], dtype=np.int32)),
        "target": mx.array(target),
        "weight": mx.array(np.array([it["weight"] for it in items], dtype=np.float32)),
    }


def lora_class():
    import mlx.core as mx
    import mlx.nn as nn

    class LoRALinear(nn.Module):
        """y = x W^T + s * x A B, with s = alpha / r (or alpha / sqrt(r) for rsLoRA).

        Only A and B train; the base layer stays frozen. With DoRA a magnitude m per output
        row also trains, and the adapted weight is renormalised row by row:
        W' = m * (W + s (A B)^T) / ||W + s (A B)^T||. The norm is treated as a constant in
        the backward pass, as in the DoRA paper (section 4.3) and PEFT.
        """

        def __init__(self, base, rank, alpha, dropout, dora=False, rslora=False):
            super().__init__()
            out_dims, in_dims = base.weight.shape
            bound = 1 / math.sqrt(in_dims)
            self.base = base
            self.lora_a = mx.random.uniform(-bound, bound, (in_dims, rank)).astype(mx.float32)
            self.lora_b = mx.zeros((rank, out_dims), dtype=mx.float32)
            self.scale = lora_scale(alpha, rank, rslora)
            self.p = dropout
            self.dora = dora
            if dora:
                self.magnitude = mx.linalg.norm(base.weight.astype(mx.float32), axis=1)

        def _delta(self):
            return self.scale * (self.lora_a @ self.lora_b).T

        def __call__(self, x):
            y = self.base(x)
            h = x.astype(mx.float32)
            if self.training and self.p > 0:
                h = h * mx.random.bernoulli(1 - self.p, h.shape) / (1 - self.p)
            update = self.scale * ((h @ self.lora_a) @ self.lora_b)
            if not self.dora:
                return y + update.astype(y.dtype)
            weight = self.base.weight.astype(mx.float32)
            norm = mx.stop_gradient(mx.linalg.norm(weight + self._delta(), axis=1))
            bias = self.base.bias.astype(mx.float32) if "bias" in self.base else 0.0
            out = (self.magnitude / norm) * (y.astype(mx.float32) - bias + update) + bias
            return out.astype(y.dtype)

        def fused(self, dtype):
            weight = self.base.weight.astype(mx.float32) + self._delta()
            if self.dora:
                weight = (self.magnitude / mx.linalg.norm(weight, axis=1))[:, None] * weight
            layer = nn.Linear(weight.shape[1], weight.shape[0], bias="bias" in self.base)
            layer.weight = weight.astype(dtype)
            if "bias" in self.base:
                layer.bias = self.base.bias.astype(dtype)
            return layer

    return LoRALinear


def load_training_model(model_dir, hp):
    """Build the decision model with frozen/trainable parts for the chosen method."""
    import mlx.core as mx
    from laya_mlx.model import DecisionModel, EncoderConfig, sanitize_weights
    from mlx.utils import tree_map

    model_dir = Path(model_dir)
    cfg = read_json(model_dir / "rl_agent_config.json")
    enc_cfg = EncoderConfig.from_dict(read_json(model_dir / "encoder/config.json"))
    model = DecisionModel(enc_cfg, cfg)
    frozen_dtype = mx.bfloat16 if hp["precision"] == "bfloat16" else mx.float32
    weights = sanitize_weights(mx.load(str(model_dir / "model.safetensors")))
    weights = {
        k: v.astype(frozen_dtype if k.startswith("encoder.") else mx.float32)
        for k, v in weights.items()
    }
    model.load_weights(list(weights.items()), strict=True)
    model.freeze()
    layers = model.encoder.layers
    if hp["method"] == "lora":
        LoRALinear = lora_class()
        chosen = layers if hp["lora_layers"] <= 0 else layers[-hp["lora_layers"] :]
        for layer in chosen:
            for parent, name in ENCODER_LINEARS:
                owner = getattr(layer, parent)
                setattr(
                    owner,
                    name,
                    LoRALinear(
                        getattr(owner, name),
                        hp["lora_rank"],
                        hp["lora_alpha"],
                        hp["lora_dropout"],
                        dora=bool(hp.get("dora")),
                        rslora=bool(hp.get("rslora")),
                    ),
                )
    elif hp["method"] == "full":
        for module in [*layers[-max(1, hp["full_layers"]) :], model.encoder.final_norm]:
            module.update(tree_map(lambda v: v.astype(mx.float32), module.parameters()))
            module.unfreeze()
    elif hp["method"] != "head":
        raise ValueError(f"Unknown method {hp['method']!r}")
    if hp["method"] == "lora":
        for layer in model.encoder.layers:
            for parent, name in ENCODER_LINEARS:
                module = getattr(getattr(layer, parent), name)
                if hasattr(module, "lora_a"):
                    keys = ["lora_a", "lora_b"] + (["magnitude"] if module.dora else [])
                    module.unfreeze(keys=keys, recurse=False)
    model.head.unfreeze()
    model.scorer.unfreeze()
    model.type_emb.unfreeze()
    mx.eval(model.parameters())
    return model, cfg


def decision_logits(
    model, batch, *, training, head_dropout=0.0, checkpoint=False, encoder_frozen=False
):
    """Same computation as DecisionModel.__call__'s option logits, plus training dropout.

    PyTorch's TransformerEncoderLayer (upstream's head) applies dropout after attention,
    inside the feed-forward block and after it; the MLX inference head has none.
    """
    import mlx.core as mx
    import mlx.nn as nn
    from laya_mlx.model import attention_masks

    def drop(x):
        if not training or head_dropout <= 0:
            return x
        return x * mx.random.bernoulli(1 - head_dropout, x.shape) / (1 - head_dropout)

    enc = model.encoder
    x = enc.embeddings(batch["input_ids"])
    masks = attention_masks(batch["attention_mask"], enc.config.local_attention)
    for layer in enc.layers:
        fn = nn.utils.checkpoint(layer) if checkpoint and not encoder_frozen else layer
        x = fn(x, masks[layer.attention_type])
    h = enc.final_norm(x).astype(mx.float32)
    if encoder_frozen:
        h = mx.stop_gradient(h)
    h = h + model.type_emb(batch["qtype"])[:, None, :]
    key_mask = batch["attention_mask"][:, None, None, :]
    for layer in model.head.layers:
        h = h + drop(layer.self_attn(layer.norm1(h), key_mask))
        h = h + drop(layer.linear2(drop(nn.relu(layer.linear1(layer.norm2(h))))))
    rows = mx.arange(h.shape[0])[:, None]
    markers = h[rows, mx.maximum(batch["marker_pos"], 0)]
    logits = model.scorer(markers).squeeze(-1).astype(mx.float32)
    return mx.where(batch["marker_mask"], logits, -1e4)


def proper_scores(q, target, mask, is_score, w_sph=0.75, w_rps=1.0, log_q=None):
    """Upstream RLCD reward: log score + spherical score - ranked probability score."""
    import mlx.core as mx

    maskf = mask.astype(mx.float32)
    q = q * maskf
    if log_q is None:
        log_q = mx.maximum(mx.log(mx.maximum(q, 1e-12)), -9.21)
    log_score = (target * mx.where(mask, log_q, 0.0)).sum(-1)
    sph = (target * q).sum(-1) / mx.maximum(mx.sqrt((q * q).sum(-1)), 1e-9)
    k = mx.maximum(maskf.sum(-1), 2.0)
    rps = (((mx.cumsum(q, -1) - mx.cumsum(target, -1)) ** 2) * maskf).sum(-1) / (k - 1)
    return log_score + w_sph * sph - w_rps * rps * is_score


def batch_loss(model, batch, hp, sigma, training=True, checkpoint=False):
    import mlx.core as mx

    logits = decision_logits(
        model,
        batch,
        training=training,
        head_dropout=hp["head_dropout"],
        checkpoint=checkpoint,
        encoder_frozen=hp["method"] == "head",
    )
    mask, target, weight = batch["marker_mask"], batch["target"], batch["weight"]
    log_p = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    ce = -(target * mx.where(mask, log_p, 0.0)).sum(-1)
    norm = weight.sum()
    ce_mean = (ce * weight).sum() / norm
    is_score = (batch["qtype"] == QTYPES["score"]).astype(mx.float32)
    objective = hp["objective"]
    if objective == "ce" or not training:
        return ce_mean, ce_mean
    if objective == "proper":
        score = proper_scores(mx.exp(log_p), target, mask, is_score, log_q=log_p)
        return -(score * weight).sum() / norm, ce_mean
    # "rlcd": upstream's Gaussian-perturbed policy gradient on the proper-score reward,
    # plus soft cross-entropy guidance, exactly as in the published fine-tuning notebook.
    group = 4
    maskf = mask.astype(mx.float32)
    k = mx.maximum(maskf.sum(-1, keepdims=True), 1.0)
    eps = mx.random.normal((group,) + logits.shape) * sigma * maskf
    eps = (eps - eps.sum(-1, keepdims=True) / k) * maskf
    z = mx.stop_gradient(logits)[None] + eps
    q = mx.softmax(mx.where(mask, z, -1e4), axis=-1)
    reward = mx.stop_gradient(proper_scores(q, target[None], mask, is_score))
    adv = reward - reward.mean(0, keepdims=True)
    adv = adv / (mx.sqrt(((adv - adv.mean()) ** 2).mean()) + 1e-6)
    log_pi = -(((z - logits[None]) ** 2) * maskf).sum(-1) / (2 * sigma**2)
    loss_rl = -((adv * log_pi) * weight).sum() / (norm * group)
    return loss_rl + ce_mean, ce_mean


def evaluate_logits(model, items, pad_id, batch_size=16):
    """Calibration-ready (qtype, logits, target) triples, with dropout disabled."""
    import mlx.core as mx
    import numpy as np

    model.eval()
    out = []
    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        batch = collate(chunk, pad_id)
        logits = decision_logits(model, batch, training=False)
        mx.eval(logits)
        logits = np.asarray(logits)
        for row, it in enumerate(chunk):
            k = len(it["markers"])
            out.append((it["qtype"], logits[row, :k].astype(np.float64), np.array(it["target"])))
    model.train()
    return out


def fuse_lora(model, dtype):
    for layer in model.encoder.layers:
        for parent, name in ENCODER_LINEARS:
            owner = getattr(layer, parent)
            module = getattr(owner, name)
            if hasattr(module, "fused"):
                setattr(owner, name, module.fused(dtype))


def save_checkpoint(model, base_dir, out_dir, cfg, questions, provenance):
    """Write a standard Laya checkpoint (PyTorch parameter names, FP16 weights).

    The same files load in laya-mlx and in the upstream PyTorch `laya` package, which is
    what later exports (CUDA, CPU, ONNX, Core ML, ...) start from.
    """
    import mlx.core as mx
    from mlx.utils import tree_flatten

    base_dir, out_dir = Path(base_dir), Path(out_dir)
    fuse_lora(model, mx.float16)
    tensors = {upstream_name(k): v.astype(mx.float16) for k, v in tree_flatten(model.parameters())}
    expected = {upstream_name(k) for k in safetensors_header(base_dir / "model.safetensors")}
    if set(tensors) != expected:
        missing, extra = expected - set(tensors), set(tensors) - expected
        raise RuntimeError(f"Checkpoint names differ from base: missing {missing}, extra {extra}")
    tmp = out_dir.with_name(out_dir.name + ".partial")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    mx.save_safetensors(str(tmp / "model.safetensors"), tensors, metadata={"format": "pt"})
    shutil.copytree(base_dir / "tokenizer", tmp / "tokenizer")
    (tmp / "encoder").mkdir()
    shutil.copy(base_dir / "encoder/config.json", tmp / "encoder/config.json")
    write_json(tmp / "rl_agent_config.json", cfg)
    write_json(tmp / "questions.json", questions)
    write_json(tmp / "laya_finetune.json", provenance)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    tmp.rename(out_dir)
    return out_dir


class MLXBackend:
    """The MLX side of trainer.fine_tune(): the operations whose code differs by framework."""

    where = ""
    labels = {}
    tool = "laya-mlx finetune"

    def seed(self, seed):
        import mlx.core as mx

        mx.random.seed(seed)

    def load(self, base_dir, hp):
        self.model, cfg = load_training_model(base_dir, hp)
        return cfg

    def parameter_counts(self):
        from mlx.utils import tree_flatten

        trainable = sum(v.size for _, v in tree_flatten(self.model.trainable_parameters()))
        total = sum(v.size for _, v in tree_flatten(self.model.parameters()))
        return trainable, total

    def prepare(self, hp, updates, checkpoint):
        import mlx.nn as nn
        import mlx.optimizers as optim

        def schedule(peak):
            warm = max(1, int(hp["warmup"] * updates))
            return optim.join_schedules(
                [
                    optim.linear_schedule(peak * 0.01, peak, warm),
                    optim.cosine_decay(peak, max(1, updates - warm), peak * 0.1),
                ],
                [warm],
            )

        head_opt = optim.AdamW(
            learning_rate=schedule(hp["head_lr"]), weight_decay=hp["weight_decay"]
        )
        if hp["method"] == "head":
            self.optimizer = head_opt
        else:
            optimizers = [
                optim.AdamW(learning_rate=schedule(hp["lr"]), weight_decay=hp["weight_decay"])
            ]
            filters = [lambda path, _: path.startswith("encoder.")]
            ratio = float(hp.get("loraplus_ratio") or 1.0)
            if hp["method"] == "lora" and ratio != 1.0:
                # LoRA+: the B matrices get their own, higher learning rate. First match wins.
                optimizers.insert(
                    0,
                    optim.AdamW(
                        learning_rate=schedule(hp["lr"] * ratio), weight_decay=hp["weight_decay"]
                    ),
                )
                filters.insert(
                    0, lambda path, _: path.startswith("encoder.") and path.endswith("lora_b")
                )
            self.optimizer = optim.MultiOptimizer([*optimizers, head_opt], filters)
        self.sigma = [0.4]
        self.loss_and_grad = nn.value_and_grad(
            self.model,
            lambda m, b: batch_loss(m, b, hp, self.sigma[0], training=True, checkpoint=checkpoint),
        )

    def train_mode(self):
        import mlx.core as mx

        self.model.train()
        mx.reset_peak_memory()

    def begin_epoch(self):
        self.accum = None

    def accumulate(self, items, pad_id, hp, sigma):
        import mlx.core as mx
        from mlx.utils import tree_map

        self.sigma[0] = sigma
        batch = collate(items, pad_id)
        (loss, ce), grads = self.loss_and_grad(self.model, batch)
        self.accum = grads if self.accum is None else tree_map(mx.add, self.accum, grads)
        # Materialize now: a lazy graph spanning several microbatches, the clip and the
        # optimizer update peaked above 12 GB on 512-token batches (under 3 GB this way).
        mx.eval(self.accum, loss, ce)
        return loss.item(), ce.item()

    def update(self, count, max_norm):
        import mlx.core as mx
        import mlx.optimizers as optim
        from mlx.utils import tree_map

        accum = tree_map(lambda g: g / count, self.accum)
        accum, norm = optim.clip_grad_norm(accum, max_norm)
        self.optimizer.update(self.model, accum)
        mx.eval(self.model.parameters(), self.optimizer.state)
        self.accum = None
        return norm.item()

    def logits(self, items, pad_id):
        return evaluate_logits(self.model, items, pad_id)

    def snapshot(self):
        from mlx.utils import tree_flatten

        return dict(tree_flatten(self.model.trainable_parameters()))

    def restore(self, params):
        from mlx.utils import tree_unflatten

        self.model.update(tree_unflatten(list(params.items())))

    def peak_gb(self):
        import mlx.core as mx

        return mx.get_peak_memory() / 2**30

    def save(self, base_dir, out_dir, cfg, questions, provenance):
        save_checkpoint(self.model, base_dir, out_dir, cfg, questions, provenance)


def fit(spec, hp, emit, workspace=WORKSPACE):
    """Fine-tune on MLX: trainer.fine_tune() with the MLX backend. Returns the summary."""
    return fine_tune(spec, hp, emit, workspace, MLXBackend())
