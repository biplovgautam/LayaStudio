"""LoRA settings shared by both training backends: which encoder matrices get
adapters, the adapter scale, and the DoRA / rsLoRA / LoRA+ variants.
"""

import math


def lora_scale(alpha, rank, rslora=False):
    """alpha / rank, or alpha / sqrt(rank) for rsLoRA."""
    return alpha / math.sqrt(rank) if rslora else alpha / rank


def check_lora_variants(hp):
    """Reject values the LoRA variants cannot use, before a run starts."""
    for key in ("dora", "rslora"):
        if key in hp and not isinstance(hp[key], bool):
            raise ValueError(f"{key} must be true or false")
    ratio = hp.get("loraplus_ratio", 1.0)
    if isinstance(ratio, bool) or not isinstance(ratio, (int, float)) or not 1 <= ratio <= 64:
        raise ValueError("loraplus_ratio must be a number from 1 (off) to 64")


def lora_variants(hp):
    """The LoRA variants a run used, for its record and its model card: e.g. ['DoRA']."""
    if hp.get("method") != "lora":
        return []
    ratio = float(hp.get("loraplus_ratio") or 1.0)
    return (
        (["DoRA"] if hp.get("dora") else [])
        + (["rsLoRA"] if hp.get("rslora") else [])
        + ([f"LoRA+ x{ratio:g}"] if ratio != 1.0 else [])
    )


ENCODER_LINEARS = (("attn", "Wqkv"), ("attn", "Wo"), ("mlp", "Wi"), ("mlp", "Wo"))
