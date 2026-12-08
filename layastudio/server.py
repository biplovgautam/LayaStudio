#!/usr/bin/env python3
"""System One Studio (formerly Laya Studio): fine-tune System One decision models on
your own data, on your own machine.

    layastudio                    # or: uv run layastudio

One command. The server answers immediately and finishes setting itself up in the
background: it detects this machine, checks the training runtime (MLX on Apple silicon,
PyTorch elsewhere), downloads a base checkpoint and fetches the public example datasets,
reporting every step on the page.

The backend (JSON API) is this file; the frontend is static/index.html, app.css and app.js,
served as they are. Both use only the Python standard library and the browser, so there is
nothing to build. Training, evaluation and
downloads run as child processes of layastudio.engine; this server schedules them, streams
their progress and serves the results.

Privacy: the server binds to 127.0.0.1 and answers only requests that carry this run's
key (from the start link it opens and prints), the page loads no external scripts, fonts or
analytics, and training/evaluation jobs run with HF_HUB_OFFLINE=1. Datasets, runs and
checkpoints stay in the workspace folder, which git ignores.
"""

import argparse
import hmac
import json
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from http import HTTPStatus
from http.cookies import CookieError, SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlparse

from . import engine, noulxp_package
from .account import Account
from .bootstrap import DEFAULT_MODEL, Bootstrap
from .examples import catalog

PACKAGE = Path(__file__).resolve().parent

MAX_BODY = 512 * 2**20
TERMINAL = {"done": "done", "error": "failed", "cancelled": "cancelled"}
TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_-]{16,128}")


def studio_token():
    """The key to this run of the studio: $LAYASTUDIO_TOKEN when set, else a new random one.

    Binding to 127.0.0.1 keeps other machines out, not other programs or other users on
    this one; the key does that. It is new at every start, so a stale tab or a leaked link
    stops working when the studio restarts."""
    chosen = os.environ.get("LAYASTUDIO_TOKEN", "").strip()
    if not chosen:
        return secrets.token_urlsafe(32)
    if not TOKEN_PATTERN.fullmatch(chosen):
        raise SystemExit("LAYASTUDIO_TOKEN must be 16-128 characters from A-Z, a-z, 0-9, _ and -")
    return chosen


class ApiError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def folders(path):
    """Sub-directories only: Finder leaves .DS_Store files in workspace folders."""
    try:
        return [p for p in path.iterdir() if p.is_dir() and not p.name.startswith(".")]
    except OSError:
        return []


def shown_path(path, root=None):
    """Short, home-free paths: readable in the UI and safe in screenshots."""
    path = Path(path).resolve()
    for base in (root, Path.cwd()):
        if base is None:
            continue
        try:
            return str(path.relative_to(base))
        except ValueError:
            continue
    return str(path).replace(str(Path.home()), "~", 1)


def dir_size(path):
    """Bytes in a folder; the Hugging Face cache's symlinks count as the files they point to."""
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                continue
    return total


def strip_records(report):
    return {k: v for k, v in report.items() if k != "records"} if report else None


# ----------------------------------------------------------------------------- jobs


class EventLog:
    """One job's events.jsonl, parsed once and afterwards only as far as it has grown.

    The page polls a running job every second and the overview lists recent jobs on every
    refresh; re-reading and re-parsing whole logs made each poll cost as much as the job's
    entire history. Only complete lines are taken: the job may be mid-write on the last one.
    """

    def __init__(self, path):
        self.path = path
        self.identity = None  # (device, inode): a replaced file is read again from the start
        self.offset = 0
        self.events = []

    def refresh(self):
        try:
            stat = self.path.stat()
        except FileNotFoundError:
            self.identity, self.offset, self.events = None, 0, []
            return self.events
        identity = (stat.st_dev, stat.st_ino)
        if identity != self.identity or stat.st_size < self.offset:
            self.identity, self.offset, self.events = identity, 0, []
        if stat.st_size == self.offset:
            return self.events
        with open(self.path, "rb") as f:
            f.seek(self.offset)
            data = f.read(stat.st_size - self.offset)
        consumed = 0
        for line in data.splitlines(keepends=True):
            if not line.endswith(b"\n"):
                break  # a line still being written
            try:
                self.events.append(json.loads(line))
            except json.JSONDecodeError:
                break  # likewise; read it again next time
            consumed += len(line)
        self.offset += consumed
        return self.events


def tail_line(path, size=2000):
    """The last non-empty line in the final `size` bytes of a file, without reading the rest."""
    try:
        with open(path, "rb") as f:
            f.seek(max(0, f.seek(0, os.SEEK_END) - size))
            tail = f.read().decode("utf-8", "replace").strip()
    except FileNotFoundError:
        return ""
    return tail.splitlines()[-1] if tail else ""


class Jobs:
    """One GPU job at a time, each a child process writing events.jsonl."""

    def __init__(self, workspace, before_start):
        self.workspace = workspace
        self.root = workspace / "jobs"
        self.root.mkdir(parents=True, exist_ok=True)
        self.procs = {}
        self.lock = threading.Lock()
        self.before_start = before_start
        self.logs = {}  # job id -> EventLog
        self.logs_lock = threading.Lock()

    def _events(self, job_id):
        """All of a job's events so far (a shared list: copy before changing it)."""
        path = self.root / engine.check_id(job_id) / "events.jsonl"
        with self.logs_lock:
            log = self.logs.get(job_id)
            if log is None:
                log = self.logs[job_id] = EventLog(path)
            events = log.refresh()
            if not events and log.identity is None:
                self.logs.pop(job_id, None)  # no file (yet, or any more): keep no entry
            return events

    def active(self):
        with self.lock:
            return next((j for j, p in self.procs.items() if p.poll() is None), None)

    def start(self, kind, spec, job_id, title):
        with self.lock:
            running = next((j for j, p in self.procs.items() if p.poll() is None), None)
            if running:
                raise ApiError(HTTPStatus.CONFLICT, f"Job {running} is still running")
            path = self.root / engine.check_id(job_id)
            path.mkdir(parents=True)
            engine.write_json(
                path / "spec.json", {**spec, "kind": kind, "workspace": str(self.workspace)}
            )
            engine.write_json(
                path / "job.json",
                {"id": job_id, "kind": kind, "title": title, "created": engine.now()},
            )
            self.before_start()
            env = {**os.environ, "HF_HUB_DISABLE_TELEMETRY": "1", "PYTHONUNBUFFERED": "1"}
            env.pop("LAYASTUDIO_TOKEN", None)  # jobs never call the API: they need no key
            if kind in ("train", "evaluate"):
                env["HF_HUB_OFFLINE"] = "1"
            log = open(path / "output.log", "w")
            self.procs[job_id] = subprocess.Popen(
                [sys.executable, "-m", "layastudio.engine", "run", str(path)],
                cwd=str(PACKAGE.parent),
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        return job_id

    def events(self, job_id, since=0):
        new = self._events(job_id)[since:]
        return new, since + len(new)

    def info(self, job_id):
        path = self.root / engine.check_id(job_id)
        job = engine.read_json(path / "job.json")
        if job is None:
            raise ApiError(HTTPStatus.NOT_FOUND, f"No job {job_id}")
        events = self._events(job_id)
        last = next((e for e in reversed(events) if e["type"] in TERMINAL), None)
        proc = self.procs.get(job_id)
        if proc is not None and proc.poll() is None:
            state = "running"
        elif last:
            state = TERMINAL[last["type"]]
        elif proc is not None:
            state = "failed"
        else:
            state = "interrupted"
        job.update(state=state, events=len(events))
        if last and last["type"] == "error":
            job["error"] = last.get("message")
        elif state in ("failed", "interrupted"):
            job["error"] = tail_line(path / "output.log") or "Process stopped"
        progress = ("phase", "step", "progress")
        job["last"] = next((e for e in reversed(events) if e["type"] in progress), None)
        return job

    def count(self):
        return len(folders(self.root))

    def list(self, limit=30):
        jobs = sorted(folders(self.root), key=lambda p: p.stat().st_mtime, reverse=True)
        out = []
        for path in jobs[:limit]:
            try:
                out.append(self.info(path.name))
            except (ApiError, ValueError, OSError):
                continue
        return out

    def cancel(self, job_id):
        proc = self.procs.get(job_id)
        if proc is None or proc.poll() is not None:
            raise ApiError(HTTPStatus.CONFLICT, "Job is not running")
        proc.terminate()

        def reap():
            try:
                proc.wait(15)
            except subprocess.TimeoutExpired:
                proc.kill()

        threading.Thread(target=reap, daemon=True).start()

    def shutdown(self):
        for proc in self.procs.values():
            if proc.poll() is None:
                proc.terminate()


# ----------------------------------------------------------------------------- playground


class Playground:
    """Warm models for interactive predictions, all on one thread (MLX is used serially)."""

    def __init__(self, workspace, capacity=2):
        self.workspace = workspace
        self.capacity = capacity
        self.models = {}
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx")
        self.pool.submit(engine.limit_mlx_cache)

    def _agent(self, ref):
        from . import runtime

        if ref not in self.models:
            while len(self.models) >= self.capacity:
                self.models.pop(next(iter(self.models)))
            path = engine.resolve_model_ref(ref, self.workspace)
            self.models[ref] = runtime.load_agent(path)
        self.models[ref] = self.models.pop(ref)  # most recently used last
        return self.models[ref]

    def predict(self, refs, state, questions):
        def run():
            results = {}
            for ref in refs:
                agent = self._agent(ref)
                started = time.perf_counter()
                out = agent.predict(state, questions)
                results[ref] = {
                    "answers": out["answers"],
                    "usage": out["usage"],
                    "latency_ms": round((time.perf_counter() - started) * 1000, 2),
                }
            return results

        return self.pool.submit(run).result()

    def unload(self):
        def run():
            from . import runtime

            self.models.clear()
            runtime.clear_cache()

        self.pool.submit(run).result()


# ----------------------------------------------------------------------------- arena


class Arena:
    """Two models playing Snake side by side, live, for anyone watching the page.

    Moves run on the playground's single MLX thread, so the arena and the playground never
    touch the GPU at the same time, and a training job stops the arena first.
    """

    BOARD_CAP = 600

    def __init__(self, workspace, playground):
        self.workspace = workspace
        self.playground = playground
        self.lock = threading.Lock()
        self.sides = []
        self.running = False
        self.thread = None
        self.speed = 8
        self.error = None

    def _new_game(self, seed):
        from .laya_mlx_free import laya_mlx_module
        from .snake import HEIGHT, INITIAL_LENGTH, WIDTH

        SnakeGame = laya_mlx_module("snake.game").SnakeGame

        return SnakeGame(WIDTH, HEIGHT, seed=seed, initial_length=INITIAL_LENGTH)

    def _new_side(self, ref, seed):
        return {
            "ref": ref,
            "game": self._new_game(seed),
            "seed": seed,
            "games": 0,
            "moves": 0,
            "apples": 0,
            "legal": 0,
            "decisions": 0,
            "best_apples": 0,
            "best_moves": 0,
            "latency": [],
            "last_death": None,
        }

    def start(self, refs, speed=8):
        self.stop()
        seed = int(time.time()) % 10000
        with self.lock:
            self.sides = [self._new_side(ref, seed + i * 977) for i, ref in enumerate(refs)]
            self.running, self.error = True, None
        self.thread = threading.Thread(target=self._loop, name="arena", daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        thread, self.thread = self.thread, None
        if thread:
            thread.join(timeout=5)

    def _loop(self):
        interval = 1 / max(1, self.speed)
        while self.running:
            started = time.perf_counter()
            try:
                self.playground.pool.submit(self._step).result()
            except Exception as error:  # noqa: BLE001 - surfaced on the page
                with self.lock:
                    self.error, self.running = f"{type(error).__name__}: {error}", False
                return
            time.sleep(max(0, interval - (time.perf_counter() - started)))

    def _step(self):
        from .laya_mlx_free import laya_mlx_module
        from .snake import QUESTIONS, render

        DIRECTIONS = laya_mlx_module("snake.game").DIRECTIONS

        for side in self.sides:
            game = side["game"]
            if not game.alive or game.won or game.ticks >= self.BOARD_CAP:
                side["games"] += 1
                side["best_apples"] = max(side["best_apples"], game.score)
                side["best_moves"] = max(side["best_moves"], game.ticks)
                side["last_death"] = game.death_reason or ("finished" if game.won else "stalled")
                side["seed"] += 1
                side["game"] = game = self._new_game(side["seed"])
            agent = self.playground._agent(side["ref"])
            started = time.perf_counter()
            answer = agent.predict(render(game), QUESTIONS)["answers"]["move"]
            side["latency"].append((time.perf_counter() - started) * 1000)
            del side["latency"][:-200]
            choice = answer["choice"] if answer["choice"] in DIRECTIONS else "UP"
            legal = {m.direction: m for m in game.moves()}.get(choice)
            side["legal"] += bool(legal and legal.legal)
            side["decisions"] += 1
            side["moves"] += 1
            side["apples"] = side["apples"] + 1 if game.step(choice) else side["apples"]

    def snapshot(self):
        from .snake import HEIGHT, WIDTH

        with self.lock:
            sides = []
            for side in self.sides:
                game = side["game"]
                body = set(game.body)
                rows = [
                    "".join(
                        "H"
                        if (x, y) == game.head
                        else "F"
                        if (x, y) == game.food
                        else "o"
                        if (x, y) in body
                        else "."
                        for x in range(WIDTH)
                    )
                    for y in range(HEIGHT)
                ]
                latency = sorted(side["latency"])
                sides.append(
                    {
                        "ref": side["ref"],
                        "board": rows,
                        "alive": game.alive,
                        "ticks": game.ticks,
                        "score": game.score,
                        "length": len(game.body),
                        "games": side["games"],
                        "total_moves": side["moves"],
                        "total_apples": side["apples"],
                        "best_apples": side["best_apples"],
                        "best_moves": side["best_moves"],
                        "legal_rate": side["legal"] / max(1, side["decisions"]),
                        "ms": latency[len(latency) // 2] if latency else None,
                        "last_death": side["last_death"],
                    }
                )
            return {
                "running": self.running,
                "speed": self.speed,
                "sides": sides,
                "width": WIDTH,
                "height": HEIGHT,
                "error": self.error,
            }


# ----------------------------------------------------------------------------- state


class Studio:
    def __init__(self, workspace, bootstrap=None):
        self.workspace = workspace
        for name in ("datasets", "runs", "evals", "jobs"):
            (workspace / name).mkdir(parents=True, exist_ok=True)
        self.playground = Playground(workspace)
        self.arena = Arena(workspace, self.playground)
        self.jobs = Jobs(workspace, self.pause_gpu)
        self.bootstrap = bootstrap or Bootstrap(workspace, download=False, fetch_examples=False)
        self.account = Account()

    def exports(self):
        out = []
        for path in sorted((self.workspace / "exports").glob("*/export.json")):
            report = engine.read_json(path)
            if report:
                report["path"] = shown_path(path.parent, self.workspace.parent)
                out.append(report)
        # NoulXP packages live with their runs (runs/<id>/noulxp), which publish them.
        for path in sorted(folders(self.workspace / "runs")):
            entry = noulxp_package.listing(path, lambda p: shown_path(p, self.workspace.parent))
            if entry:
                out.append(entry)
        return out

    def noulxp(self, run_id):
        """What the publish dialog needs: the run's package, and whether one can be built."""
        listing = noulxp_package.listing(
            self.workspace / "runs" / run_id, lambda p: shown_path(p, self.workspace.parent)
        )
        missing = noulxp_package.missing_tooling()
        return {
            "package": listing if listing and listing.get("state") == "passed" else None,
            "last": listing,
            "tooling": noulxp_package.tooling_message(missing) if missing else None,
            "test_rows": noulxp_package.TEST_ROWS,
        }

    def pause_gpu(self):
        """Give a starting job the whole GPU: stop the arena, drop warm models."""
        self.arena.stop()
        self.playground.unload()

    # --- summaries

    def system(self):
        snapshot = self.bootstrap.snapshot()
        return {
            **snapshot["machine"],
            "workspace": shown_path(self.workspace, self.workspace.parent),
            "setup": {k: snapshot[k] for k in ("state", "ready", "steps", "seconds")},
        }

    def datasets(self):
        out = []
        for path in sorted(folders(self.workspace / "datasets"), reverse=True):
            meta = engine.read_json(path / "meta.json")
            if meta:
                questions = engine.read_json(path / "questions.json", {})
                out.append(
                    {
                        k: meta.get(k)
                        for k in ("id", "name", "created", "rows", "decisions", "error_count")
                    }
                    | {"questions": {q: v["type"] for q, v in questions.items()}}
                )
        return sorted(out, key=lambda d: d["created"] or "", reverse=True)

    def runs(self):
        out = []
        for path in folders(self.workspace / "runs"):
            run = engine.read_json(path / "run.json")
            if not run:
                continue
            comparison = engine.read_json(path / "comparison.json")
            try:
                job = self.jobs.info(run["id"])
                run["state"], run["error"] = job["state"], job.get("error")
            except (ApiError, ValueError):
                run["state"] = "unknown"
            if comparison:
                run["baseline_accuracy"] = comparison["base"]["overall"]["accuracy"]
                run["accuracy"] = comparison["finetuned"]["overall"]["accuracy"]
                run["p_value"] = comparison["paired"]["overall"]["p_value"]
            run["has_model"] = (path / "model/model.safetensors").exists()
            out.append(run)
        return sorted(out, key=lambda r: r["created"], reverse=True)

    def models(self):
        base = [
            {
                "ref": f"hub:{repo}",
                "repo": repo,
                "description": desc,
                "cached": engine.hub_cached(repo),
            }
            for repo, desc in engine.BASE_MODELS.items()
        ]
        base += [
            {
                "ref": f"hub:{repo}",
                "repo": repo,
                "description": desc,
                "cached": engine.hub_cached(repo),
                "demo": True,
            }
            for repo, desc in engine.DEMO_MODELS.items()
        ]
        from . import families

        base += [
            {
                "ref": entry["ref"],
                "repo": f"{entry['repo']} (imported)",
                "description": f"Imported from {entry['source']}"
                + ("" if entry.get("trainable") else " · this family trains in a later version"),
                "cached": bool(entry.get("trainable")),
                "imported": True,
            }
            for entry in families.imports(self.workspace)
        ]
        tuned = [
            {
                "ref": f"run:{r['id']}",
                "name": r["name"],
                "base_model": r["base_model"],
                "dataset": r["dataset"],
                "dataset_name": r.get("dataset_name"),
                "method": (r.get("hyperparameters") or {}).get("method"),
                "accuracy": r.get("accuracy"),
                "baseline_accuracy": r.get("baseline_accuracy"),
                "p_value": r.get("p_value"),
                "path": shown_path(
                    self.workspace / "runs" / r["id"] / "model", self.workspace.parent
                ),
                "created": r["created"],
            }
            for r in self.runs()
            if r["has_model"] and r["state"] == "done"
        ]
        return base, tuned

    def library(self):
        """The Models page: your fine-tunes, the base checkpoints and exports, with sizes."""
        base, tuned = self.models()
        for model in base:
            model["size_bytes"] = None
            if model.get("cached"):
                try:
                    path = engine.resolve_model_ref(model["ref"], self.workspace)
                    model["size_bytes"] = dir_size(path)
                except (FileNotFoundError, ValueError, OSError):
                    pass
        for model in tuned:
            model["size_bytes"] = dir_size(self.workspace / "runs" / model["ref"][4:] / "model")
        return {"base": base, "finetuned": tuned, "exports": self.exports()}

    def _fit_inputs(self):
        machine = getattr(self.bootstrap, "machine", None)
        memory = (machine.usable_gpu_gb or machine.memory_gb) if machine else None
        return memory, (machine.accelerator or machine.backend) if machine else None

    def families(self):
        from . import families

        memory, accelerator = self._fit_inputs()
        data = families.catalogue(memory, accelerator)
        imported = {e["repo"].lower() for e in families.imports(self.workspace)}
        for family in data["families"]:
            for model in family["models"]:
                model["downloaded"] = engine.hub_cached(model["repo"])
                model["imported"] = (model.get("registry") or "").lower() in imported
        data["machine"] = {"memory_gb": memory, "accelerator": accelerator}
        return data

    def registry(self, query):
        from . import families

        memory, accelerator = self._fit_inputs()
        return families.registry_search(query, memory, accelerator)

    def overview(self):
        base, tuned = self.models()
        return {
            "system": self.system(),
            "active_job": self.jobs.active(),
            "datasets": self.datasets(),
            "runs": self.runs(),
            "models": base,
            "finetuned": tuned,
            "jobs": self.jobs.list(12),
            "job_count": self.jobs.count(),
            "exports": self.exports(),
            "examples": [
                {
                    "name": k,
                    "title": v["title"],
                    "description": v["description"],
                    "source": v["source"],
                }
                for k, v in self.examples.items()
            ],
            "hyperparameters": engine.HYPERPARAMETERS,
        }

    # --- datasets

    def dataset(self, dataset_id):
        try:
            questions, rows, meta = engine.load_dataset(dataset_id, self.workspace)
        except FileNotFoundError:
            raise ApiError(HTTPStatus.NOT_FOUND, f"No dataset {dataset_id}") from None
        sample = []
        for row in [r for r in rows if r["split"] == "train"][:30]:
            state = row["state"] if isinstance(row["state"], str) else json.dumps(row["state"])
            sample.append(
                {
                    "id": row["id"],
                    "state": state[:500],
                    "labels": {q: label_text(questions[q], t) for q, t in row["targets"].items()},
                }
            )
        evals = []
        for path in (self.workspace / "evals").glob(f"{dataset_id}--*.json"):
            report = engine.read_json(path)
            if report:
                evals.append(
                    {
                        "model": report["model"],
                        "created": report["created"],
                        "accuracy": report["overall"]["accuracy"],
                        "ece": report["overall"]["ece"],
                        "n": report["overall"]["n"],
                        "latency_ms": report["latency_ms"],
                    }
                )
        path = self.workspace / "datasets" / dataset_id
        return {
            "meta": meta,
            "questions": questions,
            "sample": sample,
            "analysis": engine.read_json(path / "analysis.json"),
            "evals": evals,
        }

    def create_dataset(self, body):
        train = body.get("train") or {}
        test = body.get("test") or {}
        if not train.get("text"):
            raise ApiError(HTTPStatus.BAD_REQUEST, "Choose a training file")
        try:
            return engine.create_dataset(
                (body.get("name") or train.get("name") or "dataset").strip(),
                body.get("questions"),
                train["text"],
                train.get("name", "train.jsonl"),
                test.get("text"),
                test.get("name"),
                int(body.get("seed", 13)),
                workspace=self.workspace,
            )
        except (ValueError, json.JSONDecodeError) as error:
            raise ApiError(HTTPStatus.BAD_REQUEST, str(error)) from None

    def analyze(self, dataset_id, ref):
        try:
            model_dir = engine.resolve_model_ref(ref, self.workspace)
        except FileNotFoundError as error:
            raise ApiError(HTTPStatus.BAD_REQUEST, str(error)) from None
        report = engine.analyze_dataset(dataset_id, model_dir, self.workspace)
        report["model"] = ref
        engine.write_json(self.workspace / "datasets" / dataset_id / "analysis.json", report)
        return report

    # --- jobs

    @property
    def examples(self):
        try:
            return catalog()
        except Exception:  # noqa: BLE001 - offline just means no examples to offer
            return {}

    def start(self, body):
        kind = body.get("kind")
        if kind in ("train", "evaluate") and not self.bootstrap.ready:
            raise ApiError(
                HTTPStatus.CONFLICT,
                "Setup is still running. Its progress is on the Datasets page.",
            )
        if kind == "publish" and not self.account.status().get("signed_in"):
            raise ApiError(
                HTTPStatus.UNAUTHORIZED,
                "Sign in to System One Models first (the button at the foot of the sidebar).",
            )
        stamp = time.strftime("%m%d-%H%M%S")
        if kind == "train":
            questions, _, meta = engine.load_dataset(body["dataset"], self.workspace)
            engine.resolve_model_ref(body["base_model"], self.workspace)
            hp = {
                k: v
                for k, v in (body.get("hyperparameters") or {}).items()
                if k in engine.HYPERPARAMETERS
            }
            try:
                engine.check_lora_variants(hp)
            except ValueError as error:
                raise ApiError(HTTPStatus.BAD_REQUEST, str(error)) from None
            name = (body.get("name") or f"{meta['name']} · {hp.get('method', 'lora')}").strip()
            run_id = f"{engine.slugify(name, 'run')[:40]}-{stamp}"
            spec = {
                "run_id": run_id,
                "dataset": body["dataset"],
                "base_model": body["base_model"],
                "hyperparameters": hp,
                "baseline": bool(body.get("baseline", True)),
            }
            engine.write_json(
                self.workspace / "runs" / run_id / "run.json",
                {
                    "id": run_id,
                    "name": name,
                    "dataset": body["dataset"],
                    "dataset_name": meta["name"],
                    "base_model": body["base_model"],
                    "hyperparameters": {**engine.HYPERPARAMETERS, **hp},
                    "created": engine.now(),
                    "questions": list(questions),
                },
            )
            try:
                return self.jobs.start("train", spec, run_id, f"Fine-tune: {name}")
            except ApiError:
                shutil.rmtree(self.workspace / "runs" / run_id, ignore_errors=True)
                raise
        if kind == "evaluate":
            engine.load_dataset(body["dataset"], self.workspace)
            engine.resolve_model_ref(body["model"], self.workspace)
            return self.jobs.start(
                "evaluate",
                {"dataset": body["dataset"], "model": body["model"]},
                f"evaluate-{stamp}",
                f"Evaluate {body['model']}",
            )
        if kind == "export":
            engine.resolve_model_ref(body["model"], self.workspace)
            from .export import PRECISIONS

            target = body.get("target", "onnx")
            if target not in PRECISIONS:
                raise ApiError(HTTPStatus.BAD_REQUEST, f"Unknown export target {target!r}")
            precision = body.get("precision", "float")
            if precision not in PRECISIONS[target]:
                raise ApiError(
                    HTTPStatus.BAD_REQUEST,
                    f"{target} exports can be {', '.join(PRECISIONS[target])}, not {precision!r}",
                )
            label = target.upper() + ("" if precision == "float" else f" ({precision})")
            spec = {"model": body["model"], "target": target, "precision": precision}
            if target == "noulxp":
                self.noulxp_ready(body["model"])
                label = "a NoulXP package"
                if body.get("test_rows") is not None:
                    spec["test_rows"] = max(0, int(body["test_rows"]))
            return self.jobs.start(
                "export", spec, f"export-{stamp}", f"Export {modelname(body['model'])} to {label}"
            )
        if kind == "publish":
            engine.resolve_model_ref(body["model"], self.workspace)
            repo = (body.get("repo") or "").strip() or None
            if repo and repo.count("/") != 1:
                raise ApiError(HTTPStatus.BAD_REQUEST, "The repository is namespace/name")
            include = bool(body.get("noulxp", True))
            if include:
                run_id = noulxp_package.locate(body["model"], self.workspace)[0]
                if not self.noulxp(run_id)["package"]:  # it is built first: can it be?
                    self.noulxp_ready(body["model"], publishing=True)
            return self.jobs.start(
                "publish",
                {
                    "model": body["model"],
                    "repo": repo,
                    "private": bool(body.get("private")),
                    "noulxp": include,
                },
                f"publish-{stamp}",
                f"Publish {modelname(body['model'])} to System One",
            )
        if kind == "download":
            from . import families

            repo = body.get("repo_id")
            known = families.find(repo or "")
            if repo not in engine.BASE_MODELS and not known:
                raise ApiError(HTTPStatus.BAD_REQUEST, "Unknown model")
            if known and known.licence_kind == "closed":
                raise ApiError(HTTPStatus.BAD_REQUEST, f"{repo} publishes no weights")
            return self.jobs.start(
                "download",
                {"repo_id": known.repo if known else repo},
                f"download-{stamp}",
                f"Download {repo}",
            )
        if kind == "import":
            repo = (body.get("repo") or "").strip().lower()
            if not re.fullmatch(r"[a-z0-9][a-z0-9._-]*/[a-z0-9][a-z0-9._-]*", repo):
                raise ApiError(HTTPStatus.BAD_REQUEST, "The repository is namespace/name")
            return self.jobs.start(
                "import",
                {"repo": repo},
                f"import-{stamp}",
                f"Import {repo} from systemonemodels.tech",
            )
        if kind == "example":
            if body.get("name") not in self.examples:
                raise ApiError(HTTPStatus.BAD_REQUEST, "Unknown example")
            return self.jobs.start(
                "example",
                {"name": body["name"]},
                f"example-{stamp}",
                f"Fetch example: {self.examples[body['name']]['title']}",
            )
        raise ApiError(HTTPStatus.BAD_REQUEST, f"Unknown job kind {kind!r}")

    def noulxp_ready(self, ref, publishing=False):
        """Refuse up front what a NoulXP build would refuse: not a run, a family without a
        NoulXP exporter, or a machine without the tooling."""
        try:
            _, _, _, run = noulxp_package.locate(ref, self.workspace)
        except ValueError as error:
            raise ApiError(HTTPStatus.BAD_REQUEST, str(error)) from None
        family, entry = noulxp_package.support(run, self.workspace)
        skip = " Or publish without a NoulXP package." if publishing else ""
        if entry["status"] != "ready":
            raise ApiError(HTTPStatus.BAD_REQUEST, noulxp_package.refusal(family) + skip)
        missing = noulxp_package.missing_tooling()
        if missing:
            raise ApiError(HTTPStatus.CONFLICT, noulxp_package.tooling_message(missing) + skip)

    # --- runs

    def run(self, run_id):
        path = self.workspace / "runs" / engine.check_id(run_id)
        run = engine.read_json(path / "run.json")
        if not run:
            raise ApiError(HTTPStatus.NOT_FOUND, f"No run {run_id}")
        job = self.jobs.info(run_id)
        base_eval = engine.read_json(
            engine.baseline_path(run["base_model"], run["dataset"], self.workspace)
        )
        return {
            "run": run,
            "job": job,
            "training": engine.read_json(path / "training.json"),
            "comparison": engine.read_json(path / "comparison.json"),
            "eval": strip_records(engine.read_json(path / "eval.json")),
            "base_eval": strip_records(base_eval),
            "model_path": (
                shown_path(path / "model", self.workspace.parent)
                if (path / "model").exists()
                else None
            ),
        }

    def errors(self, run_id, question=None, limit=60):
        path = self.workspace / "runs" / engine.check_id(run_id)
        run = engine.read_json(path / "run.json")
        tuned = engine.read_json(path / "eval.json")
        if not run or not tuned:
            raise ApiError(HTTPStatus.NOT_FOUND, "This run has no evaluation yet")
        base = (
            engine.read_json(
                engine.baseline_path(run["base_model"], run["dataset"], self.workspace)
            )
            or {}
        )
        questions, rows, _ = engine.load_dataset(run["dataset"], self.workspace)
        states = {r["id"]: r["state"] for r in rows}
        base_index = {(r["row"], r["qid"]): r for r in base.get("records", [])}
        out = []
        for rec in tuned["records"]:
            if question and rec["qid"] != question:
                continue
            gold = engine.argmax(rec["gold"])
            if engine.argmax(rec["p"]) == gold:
                continue
            qdef = questions[rec["qid"]]
            names = engine.option_names(qdef)
            state = states.get(rec["row"], "")
            state = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False)
            other = base_index.get((rec["row"], rec["qid"]))
            out.append(
                {
                    "row": rec["row"],
                    "question": rec["qid"],
                    "state": state[:800],
                    "gold": names[gold],
                    "predicted": names[engine.argmax(rec["p"])],
                    "confidence": max(rec["p"]),
                    "base_predicted": names[engine.argmax(other["p"])] if other else None,
                    "base_correct": bool(other and engine.argmax(other["p"]) == gold),
                }
            )
        out.sort(key=lambda e: -e["confidence"])
        return {"count": len(out), "errors": out[:limit]}

    def delete(self, kind, item_id):
        engine.check_id(item_id)
        if self.jobs.active() == item_id:
            raise ApiError(HTTPStatus.CONFLICT, "Cancel the running job first")
        if kind == "datasets":
            for path in (self.workspace / "evals").glob(f"{item_id}--*.json"):
                path.unlink()
        path = self.workspace / kind / item_id
        if not path.exists():
            raise ApiError(HTTPStatus.NOT_FOUND, "Not found")
        shutil.rmtree(path)
        if kind == "runs":
            shutil.rmtree(self.workspace / "jobs" / item_id, ignore_errors=True)
        return {"deleted": item_id}

    def arena_start(self, body):
        if self.jobs.active():
            raise ApiError(HTTPStatus.CONFLICT, "A job is running; the arena pauses for it.")
        refs = body.get("models") or []
        if not 1 <= len(refs) <= 2:
            raise ApiError(HTTPStatus.BAD_REQUEST, "Pick one or two models")
        for ref in refs:
            resolve = engine.resolve_model_ref(ref, self.workspace)  # fails loudly if missing
            del resolve
        self.arena.start(refs, speed=max(1, min(20, int(body.get("speed", 8)))))
        return self.arena.snapshot()

    def predict(self, body):
        if self.jobs.active():
            raise ApiError(
                HTTPStatus.CONFLICT,
                "A job is running. The playground pauses so the "
                "job has the GPU and memory to itself.",
            )
        refs = body.get("models") or []
        if not refs or len(refs) > 4:
            raise ApiError(HTTPStatus.BAD_REQUEST, "Choose between one and four models")
        try:
            questions = engine.validate_questions(body.get("questions"))
        except (ValueError, json.JSONDecodeError) as error:
            raise ApiError(HTTPStatus.BAD_REQUEST, str(error)) from None
        state = body.get("state")
        if state in (None, ""):
            raise ApiError(HTTPStatus.BAD_REQUEST, "Enter a state")
        try:
            return {"results": self.playground.predict(refs, state, questions)}
        except FileNotFoundError as error:
            raise ApiError(HTTPStatus.BAD_REQUEST, str(error)) from None


def modelname(ref):
    return ref.split(":", 1)[-1].split("/")[-1]


def label_text(qdef, target):
    names = engine.option_names(qdef)
    if max(target) >= 0.999:
        return names[engine.argmax(target)]
    return ", ".join(f"{n} {p:.0%}" for n, p in zip(names, target) if p > 0)


# ----------------------------------------------------------------------------- http


LOCKED_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>System One Studio</title>
<style>
body { font: 16px/1.55 -apple-system, BlinkMacSystemFont, "Segoe UI", system-ui, sans-serif;
       max-width: 36rem; margin: 14vh auto; padding: 0 1.5rem; color: #1f1d4d; }
h1 { font-size: 1.4rem; }
code { background: #eceefe; padding: .1em .35em; border-radius: 4px; }
</style>
</head>
<body>
<h1>Open the studio from its start link</h1>
<p>The studio answers only the browser it was opened in. Use the link printed in the terminal
where it is running: it ends in <code>?token=&hellip;</code>. Starting the studio again
(<code>layastudio</code> or <code>systemone run studio</code>) opens a new link for you.</p>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    studio: Studio = None
    port = 8765
    # This run's key (main sets it from studio_token()). Every request must carry it, as the
    # cookie the start link sets or as "Authorization: Bearer <key>". None refuses everything.
    token: str | None = None
    # Seconds a connection may wait on the client - for the request, or mid-body - before it is
    # dropped, so a stalled or half-sent request cannot hold a thread forever. Not a limit on
    # how long the studio takes to answer: training runs in jobs, and the page polls.
    timeout = 120
    server_version = "SystemOneStudio/1"

    def log_message(self, fmt, *args):
        if os.environ.get("LAYA_STUDIO_VERBOSE"):
            super().log_message(fmt, *args)

    def _cookie_name(self):
        """Per port: browsers share cookies across ports, and two studios may run at once."""
        return f"studio-key-{self.server.server_address[1]}"

    def _presented_key(self):
        auth = self.headers.get("Authorization") or ""
        if auth[:7].lower() == "bearer ":
            return auth[7:].strip()
        jar = SimpleCookie()
        try:
            jar.load(self.headers.get("Cookie") or "")
        except CookieError:
            return None
        morsel = jar.get(self._cookie_name())
        return morsel.value if morsel else None

    def _key_matches(self, presented):
        if not self.token or not presented:
            return False
        return hmac.compare_digest(presented.encode(), self.token.encode())

    def _enter(self, query):
        """The start link: swap the key in the URL for a cookie, then drop it from the URL."""
        rest = {k: v for k, v in query.items() if k != "token"}
        self.send_response(HTTPStatus.SEE_OTHER)
        self.send_header("Location", "/" + (f"?{urlencode(rest)}" if rest else ""))
        self.send_header(
            "Set-Cookie", f"{self._cookie_name()}={self.token}; Path=/; HttpOnly; SameSite=Strict"
        )
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _allowed(self):
        """Refuse DNS-rebinding and cross-site requests, before the key is even looked at."""
        host = (self.headers.get("Host") or "").split(":")[0]
        if host not in ("127.0.0.1", "localhost"):
            return False
        origin = self.headers.get("Origin")
        if origin and urlparse(origin).hostname not in ("127.0.0.1", "localhost"):
            return False
        return True

    def _send(self, status, body, content_type="application/json"):
        data = (
            body
            if isinstance(body, bytes)
            else json.dumps(engine.finite(body), ensure_ascii=False).encode()
        )
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        if content_type.startswith("text/html"):
            self.send_header(
                "Content-Security-Policy",
                # Scripts only from the studio's own files: an injected <script> or
                # onclick= does not run. Styles still allow the page's style="" attributes.
                "default-src 'self'; script-src 'self'; "
                "style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
                "connect-src 'self'; frame-ancestors 'none'",
            )
        self.end_headers()
        self.wfile.write(data)

    def _send_doc(self, name):
        """Screenshots and the logo, when the studio runs from a checkout."""
        if not re.fullmatch(r"[a-z0-9][a-z0-9.-]{0,60}\.(png|svg)", name):
            raise ApiError(HTTPStatus.NOT_FOUND, "Not found")
        path = PACKAGE.parent / "docs" / name
        if not path.is_file():
            raise ApiError(HTTPStatus.NOT_FOUND, "Not found")
        kind = "image/svg+xml" if name.endswith(".svg") else "image/png"
        self._send(HTTPStatus.OK, path.read_bytes(), kind)

    def _body(self):
        """The JSON body, read exactly as declared: no more, no less, and not forever."""
        if not (self.headers.get("Content-Type") or "").startswith("application/json"):
            raise ApiError(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "Send application/json")
        if self.headers.get("Transfer-Encoding"):
            # Without a length a chunked body would be read as empty, and the request
            # would run with {} instead of what was sent.
            raise ApiError(HTTPStatus.LENGTH_REQUIRED, "Send the body with a Content-Length")
        declared = (self.headers.get("Content-Length") or "0").strip()
        if not re.fullmatch(r"\d{1,12}", declared):
            # A negative length would read until the client hangs up.
            raise ApiError(HTTPStatus.BAD_REQUEST, "Invalid Content-Length")
        length = int(declared)
        if length > MAX_BODY:
            raise ApiError(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "Upload is larger than 512 MB")
        try:
            data = self.rfile.read(length)
        except TimeoutError:
            raise ApiError(HTTPStatus.REQUEST_TIMEOUT, "The request body stopped arriving") from None
        if len(data) < length:
            raise ApiError(HTTPStatus.BAD_REQUEST, "The body is shorter than its Content-Length")
        try:
            return json.loads(data or b"{}")
        except json.JSONDecodeError:
            raise ApiError(HTTPStatus.BAD_REQUEST, "Invalid JSON body") from None

    def _dispatch(self, method):
        if not self._allowed():
            return self._send(HTTPStatus.FORBIDDEN, {"error": "Forbidden"})
        url = urlparse(self.path)
        parts = [p for p in url.path.split("/") if p]
        query = {k: v[-1] for k, v in parse_qs(url.query).items()}
        if method == "GET" and not parts and "token" in query and self._key_matches(query["token"]):
            return self._enter(query)
        if not self._key_matches(self._presented_key()):
            if method == "GET" and not parts:
                return self._send(
                    HTTPStatus.UNAUTHORIZED, LOCKED_PAGE.encode(), "text/html; charset=utf-8"
                )
            return self._send(
                HTTPStatus.UNAUTHORIZED,
                {"error": "This studio needs its key: open the start link printed in its terminal"},
            )
        studio = self.studio
        try:
            if method == "GET" and not parts:
                return self._send(HTTPStatus.OK, PAGE.encode(), "text/html; charset=utf-8")
            if method == "GET" and len(parts) == 2 and parts[0] == "static":
                if parts[1] not in ASSETS:
                    raise ApiError(HTTPStatus.NOT_FOUND, "Not found")
                return self._send(HTTPStatus.OK, ASSETS[parts[1]], STATIC_TYPES[parts[1]])
            if method == "GET" and len(parts) == 2 and parts[0] == "docs":
                return self._send_doc(parts[1])
            if not parts or parts[0] != "api":
                raise ApiError(HTTPStatus.NOT_FOUND, "Not found")
            route = parts[1:]
            if method == "GET":
                if route == ["state"]:
                    return self._send(HTTPStatus.OK, studio.overview())
                if route == ["arena"]:
                    return self._send(HTTPStatus.OK, studio.arena.snapshot())
                if route == ["account"]:
                    return self._send(HTTPStatus.OK, studio.account.status())
                if route == ["families"]:
                    return self._send(HTTPStatus.OK, studio.families())
                if route == ["models"]:
                    return self._send(HTTPStatus.OK, studio.library())
                if route == ["jobs"]:
                    return self._send(
                        HTTPStatus.OK, {"jobs": studio.jobs.list(100), "count": studio.jobs.count()}
                    )
                if route == ["registry"]:
                    return self._send(HTTPStatus.OK, {"items": studio.registry(query.get("q"))})
                if len(route) == 2 and route[0] == "datasets":
                    return self._send(HTTPStatus.OK, studio.dataset(engine.check_id(route[1])))
                if len(route) == 2 and route[0] == "jobs":
                    since = int(query.get("since", 0))
                    events, nxt = studio.jobs.events(route[1], since)
                    return self._send(
                        HTTPStatus.OK,
                        {"job": studio.jobs.info(route[1]), "events": events, "next": nxt},
                    )
                if len(route) == 2 and route[0] == "runs":
                    return self._send(HTTPStatus.OK, studio.run(route[1]))
                if len(route) == 3 and route[0] == "runs" and route[2] == "noulxp":
                    return self._send(HTTPStatus.OK, studio.noulxp(engine.check_id(route[1])))
                if len(route) == 3 and route[0] == "runs" and route[2] == "errors":
                    return self._send(
                        HTTPStatus.OK,
                        studio.errors(route[1], query.get("question"), int(query.get("limit", 60))),
                    )
            elif method == "POST":
                body = self._body()
                if route == ["datasets"]:
                    return self._send(HTTPStatus.CREATED, studio.create_dataset(body))
                if len(route) == 3 and route[0] == "datasets" and route[2] == "analyze":
                    return self._send(
                        HTTPStatus.OK, studio.analyze(engine.check_id(route[1]), body.get("model"))
                    )
                if route == ["jobs"]:
                    return self._send(HTTPStatus.CREATED, {"id": studio.start(body)})
                if len(route) == 3 and route[0] == "jobs" and route[2] == "cancel":
                    studio.jobs.cancel(engine.check_id(route[1]))
                    return self._send(HTTPStatus.OK, {"cancelled": route[1]})
                if route == ["predict"]:
                    return self._send(HTTPStatus.OK, studio.predict(body))
                if route == ["account", "login"]:
                    return self._send(HTTPStatus.OK, studio.account.start())
                if route == ["account", "cancel"]:
                    return self._send(HTTPStatus.OK, studio.account.cancel())
                if route == ["account", "logout"]:
                    return self._send(HTTPStatus.OK, studio.account.logout())
                if route == ["arena", "start"]:
                    return self._send(HTTPStatus.OK, studio.arena_start(body))
                if route == ["arena", "stop"]:
                    studio.arena.stop()
                    return self._send(HTTPStatus.OK, studio.arena.snapshot())
            elif method == "DELETE" and len(route) == 2 and route[0] in ("datasets", "runs"):
                self._body()
                return self._send(HTTPStatus.OK, studio.delete(route[0], route[1]))
            raise ApiError(HTTPStatus.NOT_FOUND, "Not found")
        except ApiError as error:
            self._send(error.status, {"error": str(error)})
        except (ValueError, KeyError, FileNotFoundError) as error:
            self._send(HTTPStatus.BAD_REQUEST, {"error": f"{type(error).__name__}: {error}"})
        except Exception as error:  # noqa: BLE001 - report instead of dropping the connection
            self._send(
                HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"{type(error).__name__}: {error}"}
            )

    def do_GET(self):
        self._dispatch("GET")

    def do_POST(self):
        self._dispatch("POST")

    def do_DELETE(self):
        self._dispatch("DELETE")


def stop(*_):
    raise KeyboardInterrupt


def find_port(preferred, host="127.0.0.1", tries=20):
    """Use the next free port if the preferred one is taken, so a second copy still starts."""
    import socket

    for port in range(preferred, preferred + tries):
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                probe.bind((host, port))
                return port
            except OSError:
                continue
    raise SystemExit(f"No free port between {preferred} and {preferred + tries}")


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="layastudio", description="Fine-tune Laya on your own data, on your own machine"
    )
    parser.add_argument("--port", type=int, default=8765, help="Default 8765, or the next free")
    parser.add_argument(
        "--workspace",
        type=Path,
        default=engine.WORKSPACE,
        help=f"Datasets, runs and checkpoints (default: {engine.WORKSPACE})",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Base checkpoint to prepare")
    parser.add_argument("--no-download", action="store_true", help="Never download a model")
    parser.add_argument("--no-examples", action="store_true", help="Skip the example datasets")
    parser.add_argument("--no-browser", action="store_true", help="Do not open a browser tab")
    args = parser.parse_args(argv)

    workspace = args.workspace.expanduser().resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("LAYASTUDIO_HOME", str(workspace))
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    engine.WORKSPACE = workspace

    port = find_port(args.port)
    token = studio_token()
    url = f"http://127.0.0.1:{port}/?token={token}"
    bootstrap = Bootstrap(
        workspace,
        model=args.model,
        download=not args.no_download,
        fetch_examples=not args.no_examples,
    )
    Handler.studio = Studio(workspace, bootstrap)
    Handler.port = port
    Handler.token = token
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(
        f"System One Studio  {url}\n"
        "            (this link carries this run's key: the studio answers no one without it)\n"
        f"Workspace   {workspace}\n"
        "Setting up in the background (machine check, model, examples) - the page shows "
        "progress.\nPress Ctrl+C to stop."
    )
    bootstrap.start()
    if not args.no_browser:
        threading.Timer(0.6, webbrowser.open, [url]).start()
    signal.signal(signal.SIGTERM, stop)  # `kill` stops running jobs too, like Ctrl+C
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        Handler.studio.arena.stop()
        Handler.studio.jobs.shutdown()
        server.server_close()


# ----------------------------------------------------------------------------- page

# The page lives in static/: index.html, app.css and app.js, read once at start.
STATIC = PACKAGE / "static"
STATIC_TYPES = {
    "app.js": "text/javascript; charset=utf-8",
    "app.css": "text/css; charset=utf-8",
}
PAGE = (STATIC / "index.html").read_text()
ASSETS = {name: (STATIC / name).read_text() for name in STATIC_TYPES}
ASSETS["app.js"] = ASSETS["app.js"].replace("__MAX_BODY__", str(MAX_BODY))
ASSETS = {name: text.encode() for name, text in ASSETS.items()}

if __name__ == "__main__":
    main()
