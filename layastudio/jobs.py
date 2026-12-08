"""The job runner. The web server runs every heavy task as a child process, so a crash,
a cancel or an out-of-memory error never takes the UI down, and memory goes back to the
system as soon as a job ends:

    python -m layastudio.engine run <job_dir>     # reads spec.json, appends events.jsonl
"""

import json
import signal
import time
import traceback
from pathlib import Path

from .core import (
    BASE_MODELS,
    CHECKPOINT_FILES,
    WORKSPACE,
    finite,
    hub_commit,
    hub_revision,
    read_json,
    write_json,
)
from .evaluation import baseline_path, evaluate
from .trainer import train


class Cancelled(Exception):
    pass




def download(spec, emit):
    from huggingface_hub import snapshot_download

    repo = spec["repo_id"]
    emit("phase", phase="download", message=f"Downloading {repo} from Hugging Face")
    # A Laya base needs only its checkpoint files - all resolve_model_ref reads - so the rest
    # of its repository is not fetched. A catalogue model of another family keeps all of it.
    patterns = list(CHECKPOINT_FILES) if repo in BASE_MODELS else None
    path = snapshot_download(repo, revision=hub_revision(repo), allow_patterns=patterns)
    emit("result", path=path, revision=hub_commit(path))


def limit_mlx_cache():
    """Cap MLX's buffer cache. Batches of varying length leave freed buffers behind, and an
    uncapped cache grew past 10 GB in a few dozen steps on a 16 GB Mac, pushing it into swap.
    Nothing to do on PyTorch."""
    from . import runtime

    runtime.limit_cache()


def run_job(job_dir):
    job_dir = Path(job_dir)
    spec = read_json(job_dir / "spec.json")
    events = open(job_dir / "events.jsonl", "a", buffering=1)

    def emit(kind, **data):
        event = finite({"t": round(time.time(), 3), "type": kind, **data})
        events.write(json.dumps(event, ensure_ascii=False, default=float) + "\n")

    def on_term(*_):
        raise Cancelled()

    signal.signal(signal.SIGTERM, on_term)
    workspace = Path(spec.get("workspace", WORKSPACE))
    try:
        limit_mlx_cache()
        kind = spec["kind"]
        if kind == "download":
            download(spec, emit)
        elif kind == "example":
            from .examples import fetch_example

            meta = fetch_example(spec["name"], emit, workspace)
            emit("result", dataset=meta["id"])
        elif kind == "evaluate":
            report = evaluate(spec["model"], spec["dataset"], emit, workspace)
            write_json(baseline_path(spec["model"], spec["dataset"], workspace), report)
            emit("result", accuracy=report["overall"]["accuracy"])
        elif kind == "train":
            train(spec, emit, workspace)
        elif kind == "export":
            from .export import export

            export(
                spec["model"],
                spec["target"],
                workspace,
                emit,
                precision=spec.get("precision", "float"),
                test_rows=spec.get("test_rows"),
            )
        elif kind == "import":
            from .families import import_from_registry

            entry = import_from_registry(spec["repo"], emit, workspace, spec.get("version"))
            emit("result", ref=entry["ref"], path=entry["path"])
        elif kind == "publish":
            from .publish_systemone import publish

            publish(
                spec["model"],
                spec.get("repo"),
                workspace,
                emit,
                private=bool(spec.get("private")),
                noulxp=bool(spec.get("noulxp", True)),
            )
        else:
            raise ValueError(f"Unknown job kind {kind!r}")
        emit("done")
        return 0
    except (Cancelled, KeyboardInterrupt):
        emit("cancelled")
        return 143
    except BaseException as error:  # noqa: BLE001 - every failure must reach the UI
        emit("error", message=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
        return 1
