"""Shared foundations: where the workspace lives, the models the studio knows, JSON
files, ids, and turning a model reference into a checkpoint folder.

Everything else in the studio builds on this module, and it builds on nothing of the
studio's own except laya_mlx_free, so it imports on every machine, with or without MLX.
"""

import json
import math
import os
import re
import struct
import time
from pathlib import Path

from .laya_mlx_free import laya_mlx_module

# laya_mlx's plain-Python helpers: imported normally on Apple silicon, from their files elsewhere.
_common = laya_mlx_module("common")
QTYPES = _common.QTYPES
build_prefix = _common.build_prefix
build_sequence = _common.build_sequence
render_options = _common.render_options
serialize_state = _common.serialize_state
temp_bucket = _common.temp_bucket

PACKAGE = Path(__file__).resolve().parent


def default_workspace():
    """Where datasets, runs and checkpoints live.

    $LAYASTUDIO_HOME wins; a git checkout keeps its workspace beside the code; an installed
    copy uses ~/.layastudio so nothing is written into site-packages.
    """
    if os.environ.get("LAYASTUDIO_HOME"):
        return Path(os.environ["LAYASTUDIO_HOME"]).expanduser().resolve()
    checkout = PACKAGE.parent
    if (checkout / "pyproject.toml").exists():
        return checkout / "workspace"
    return Path.home() / ".layastudio" / "workspace"


WORKSPACE = default_workspace()

BASE_MODELS = {
    "convaiinnovations/laya": "English · ModernBERT-large · 421M · 512 tokens · original PyTorch release",
    "aac6fef/laya-mlx": "English · ModernBERT-large · 421M · 512 tokens · MLX port",
    "aac6fef/laya-multilingual-mlx": "Multilingual · mmBERT-base · 322M · 1,024 tokens",
    "aac6fef/laya-typed-decisions-mlx": "Typed-decisions · ModernBERT-large · 421M · 1,024 tokens",
}
# Fine-tuned checkpoints published from System One Studio runs, fetched at startup so the arena
# works before anyone has trained anything. Override with $LAYASTUDIO_DEMO_MODELS
# ("" disables them, or a comma-separated list of repositories).
DEMO_MODELS = {
    "madhavbiplov/laya-snake-mlx": "Snake · fine-tuned in System One Studio (322M, multilingual base)",
}
if os.environ.get("LAYASTUDIO_DEMO_MODELS") is not None:
    DEMO_MODELS = {
        repo.strip(): "Fine-tuned demo"
        for repo in os.environ["LAYASTUDIO_DEMO_MODELS"].split(",")
        if repo.strip()
    }

# The commit each repository above was tested at. Downloads and lookups ask for exactly that
# commit, so a branch that moves or a file replaced upstream cannot change a base model under
# a run without anyone noticing. A repository not listed here resolves to its main branch.
# Either way, the commit a run actually trained from is recorded in its provenance
# (laya_finetune.json, "base_revision"). To move a pin: update the hash, then re-measure.
PINNED_REVISIONS = {
    "aac6fef/laya-mlx": "20aed815fc6acde75733882e7ec0e3f28aeb9717",
    "convaiinnovations/laya": "ed6524f5ce8961e6b8dbd25004fa9b8ac8e80ec5",
    "madhavbiplov/laya-snake-mlx": "1a7117493328f1e649c23c149daebfe0f678b621",
}


def hub_revision(repo_id):
    """The commit to fetch for a repository: its pin, or None for the main branch."""
    return PINNED_REVISIONS.get(repo_id)


def hub_commit(path):
    """The Hugging Face commit a checkpoint folder from the hub cache holds, else None."""
    path = Path(path)
    if path.parent.name == "snapshots" and re.fullmatch(r"[0-9a-f]{40}", path.name):
        return path.name
    return None


CHECKPOINT_FILES = ("model.safetensors", "rl_agent_config.json", "encoder/*", "tokenizer/*")
STATE_KEYS = ("state", "text", "input", "message", "content")
SPLITS = {"train": "train", "val": "val", "valid": "val", "validation": "val", "test": "test"}
ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9-]{0,80}$")

HYPERPARAMETERS = {
    "method": "lora",  # lora | head | full
    "objective": "proper",  # proper | rlcd | ce
    "epochs": 4,
    "batch_size": 8,
    "grad_accum": 2,
    "lr": 2e-4,  # LoRA adapters, or the unfrozen encoder layers when method == "full"
    "head_lr": 1e-4,  # decision head, scorer and question-type embedding
    "lora_rank": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    # LoRA variants, combinable: DoRA learns each output row's magnitude separately from
    # the adapted direction; rsLoRA scales by alpha / sqrt(rank) instead of alpha / rank,
    # which keeps high ranks training; LoRA+ trains the B matrices at loraplus_ratio times
    # the learning rate (1 = off; the paper suggests 16).
    "dora": False,
    "rslora": False,
    "loraplus_ratio": 1.0,
    "lora_layers": 0,  # 0 = every encoder layer, otherwise the top N
    "full_layers": 4,  # method == "full": unfreeze the top N encoder layers
    "head_dropout": 0.1,  # upstream trains its head with PyTorch's default dropout 0.1
    "weight_decay": 0.01,
    "warmup": 0.06,
    "max_grad_norm": 1.0,
    "shuffle_options": True,
    "class_weighting": "none",  # none | balanced
    "patience": 2,
    "grad_checkpoint": "auto",  # auto | on | off
    "precision": "bfloat16",  # frozen encoder weights; trainable weights always stay float32
    "seed": 13,
}


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def finite(value):
    """JSON-safe copy: NaN/inf become null so browsers can parse every report."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite(v) for v in value]
    return value


def read_json(path, default=None):
    """Read JSON, or return the default. Missing, unreadable and half-written files all
    count as absent: the workspace is a folder people (and Finder) poke at."""
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(finite(value), indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def slugify(text, fallback="item"):
    slug = re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-")[:40]
    return slug or fallback


def check_id(value):
    if not isinstance(value, str) or not ID_PATTERN.match(value):
        raise ValueError(f"Invalid id: {value!r}")
    return value




def resolve_model_ref(ref, workspace=WORKSPACE, allow_download=False):
    """'hub:<repo>', 'run:<id>' or 'path:<dir>' -> local checkpoint directory."""
    kind, _, value = str(ref).partition(":")
    if kind == "run":
        path = workspace / "runs" / check_id(value) / "model"
    elif kind == "path":
        path = Path(value).expanduser()
    elif kind == "hub":
        from huggingface_hub import snapshot_download

        try:
            path = Path(
                snapshot_download(
                    value,
                    revision=hub_revision(value),
                    allow_patterns=list(CHECKPOINT_FILES),
                    local_files_only=not allow_download,
                )
            )
        except Exception as error:
            raise FileNotFoundError(f"{value} is not downloaded yet. Download it first.") from error
    else:
        raise ValueError(f"Unknown model reference {ref!r}")
    for name in (
        "model.safetensors",
        "rl_agent_config.json",
        "encoder/config.json",
        "tokenizer/tokenizer.json",
    ):
        if not (path / name).is_file():
            raise FileNotFoundError(f"Not a complete Laya checkpoint: {path / name} is missing")
    return path


def hub_cached(repo_id):
    try:
        resolve_model_ref(f"hub:{repo_id}")
        return True
    except (FileNotFoundError, ValueError):
        return False


def safetensors_header(path):
    """Tensor names, shapes and dtypes, read without loading any weights."""
    with open(path, "rb") as f:
        (size,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(size))
    header.pop("__metadata__", None)
    return header


def upstream_name(name):
    """Inverse of laya_mlx.model.sanitize_weights: MLX parameter name -> PyTorch name."""
    name = name.replace(".in_proj.weight", ".in_proj_weight")
    name = name.replace(".in_proj.bias", ".in_proj_bias")
    for prefix in ("scorer", "act_head"):
        if name.startswith(prefix + ".layers."):
            name = prefix + "." + name[len(prefix) + len(".layers.") :]
    return name
