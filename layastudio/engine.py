"""System One Studio's engine: datasets, training, calibration, evaluation, the job runner.

The code lives in focused modules; this one gathers their names, so `from layastudio import
engine` and `engine.<name>` keep working, and the server still starts jobs with

    python -m layastudio.engine run <job_dir>     # reads spec.json, appends events.jsonl

    core.py         workspace, known models and their pinned commits, JSON files, ids,
                    model references
    questions.py    question validation and option labels
    stats.py        calibration, metrics, Wilson intervals, McNemar, comparisons
    data.py         parsing, splits, the token budget check, encoding and batching
    lora.py         LoRA settings shared by both backends
    mlx_engine.py   the MLX backend (Apple silicon)
    torch_engine.py the PyTorch backend (everywhere else)
    trainer.py      the training loop both backends share, and a run end to end
    evaluation.py   test-split scoring, the cached baseline, latency
    jobs.py         the child-process job runner

Nothing here sends data anywhere. Training and evaluation jobs run with HF_HUB_OFFLINE=1;
only explicit model downloads and the optional public example datasets use the network.
"""

import os
import sys

from .core import (  # noqa: F401 - re-exported
    BASE_MODELS,
    CHECKPOINT_FILES,
    DEMO_MODELS,
    HYPERPARAMETERS,
    ID_PATTERN,
    PACKAGE,
    PINNED_REVISIONS,
    QTYPES,
    SPLITS,
    STATE_KEYS,
    WORKSPACE,
    build_prefix,
    build_sequence,
    check_id,
    default_workspace,
    finite,
    hub_cached,
    hub_commit,
    hub_revision,
    now,
    read_json,
    render_options,
    resolve_model_ref,
    safetensors_header,
    serialize_state,
    slugify,
    temp_bucket,
    upstream_name,
    write_json,
)
from .data import (  # noqa: F401 - re-exported
    analyze_dataset,
    assign_splits,
    class_weights,
    create_dataset,
    encode_items,
    label_counts,
    load_dataset,
    make_batches,
    normalize_record,
    parse_rows,
)
from .evaluation import (  # noqa: F401 - re-exported
    baseline,
    baseline_path,
    evaluate,
    paired_latency,
)
from .jobs import (  # noqa: F401 - re-exported
    Cancelled,
    download,
    limit_mlx_cache,
    run_job,
)
from .lora import (  # noqa: F401 - re-exported
    ENCODER_LINEARS,
    check_lora_variants,
    lora_scale,
    lora_variants,
)
from .mlx_engine import (  # noqa: F401 - re-exported
    batch_loss,
    collate,
    decision_logits,
    evaluate_logits,
    fit,
    fuse_lora,
    load_training_model,
    lora_class,
    proper_scores,
    save_checkpoint,
)
from .questions import (  # noqa: F401 - re-exported
    answer_target,
    argmax,
    internal_question,
    option_labels,
    option_names,
    resolve_label,
    validate_questions,
)
from .stats import (  # noqa: F401 - re-exported
    THRESHOLDS,
    calibrate,
    calibrated_ece,
    compare,
    ece,
    fit_temperature,
    mcnemar,
    metrics,
    nll_at,
    percentile,
    probabilities,
    wilson,
)
from .trainer import (  # noqa: F401 - re-exported
    train,
)

__all__ = [
    "BASE_MODELS",
    "CHECKPOINT_FILES",
    "DEMO_MODELS",
    "HYPERPARAMETERS",
    "ID_PATTERN",
    "PACKAGE",
    "PINNED_REVISIONS",
    "QTYPES",
    "SPLITS",
    "STATE_KEYS",
    "WORKSPACE",
    "build_prefix",
    "build_sequence",
    "check_id",
    "default_workspace",
    "finite",
    "hub_cached",
    "hub_commit",
    "hub_revision",
    "now",
    "read_json",
    "render_options",
    "resolve_model_ref",
    "safetensors_header",
    "serialize_state",
    "slugify",
    "temp_bucket",
    "upstream_name",
    "write_json",
    "answer_target",
    "argmax",
    "internal_question",
    "option_labels",
    "option_names",
    "resolve_label",
    "validate_questions",
    "THRESHOLDS",
    "calibrate",
    "calibrated_ece",
    "compare",
    "ece",
    "fit_temperature",
    "mcnemar",
    "metrics",
    "nll_at",
    "percentile",
    "probabilities",
    "wilson",
    "analyze_dataset",
    "assign_splits",
    "class_weights",
    "create_dataset",
    "encode_items",
    "label_counts",
    "load_dataset",
    "make_batches",
    "normalize_record",
    "parse_rows",
    "ENCODER_LINEARS",
    "check_lora_variants",
    "lora_scale",
    "lora_variants",
    "batch_loss",
    "collate",
    "decision_logits",
    "evaluate_logits",
    "fit",
    "fuse_lora",
    "load_training_model",
    "lora_class",
    "proper_scores",
    "save_checkpoint",
    "baseline",
    "baseline_path",
    "evaluate",
    "paired_latency",
    "train",
    "Cancelled",
    "download",
    "limit_mlx_cache",
    "run_job",
]


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    if len(sys.argv) != 3 or sys.argv[1] != "run":
        sys.exit("usage: python -m layastudio.engine run <job_dir>")
    sys.exit(run_job(sys.argv[2]))
