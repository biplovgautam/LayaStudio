"""Datasets: parsing uploads (JSONL, JSON, CSV/TSV), stratified splits, the token
budget check, and turning rows into encoded training items and batches.
"""

import csv
import hashlib
import io
import json
import math
import random
from pathlib import Path

from .core import (
    QTYPES,
    SPLITS,
    STATE_KEYS,
    WORKSPACE,
    build_prefix,
    build_sequence,
    check_id,
    now,
    read_json,
    render_options,
    serialize_state,
    slugify,
    write_json,
)
from .laya_mlx_free import laya_mlx_module
from .questions import answer_target, argmax, internal_question, option_labels, validate_questions
from .stats import percentile


def _records(text, filename):
    """Yield (line, record) from JSONL, a JSON array, {"rows": [...]}, CSV or TSV."""
    name = (filename or "").lower()
    stripped = text.lstrip("﻿").strip()
    if name.endswith((".csv", ".tsv")):
        delimiter = "\t" if name.endswith(".tsv") else ","
        reader = csv.DictReader(io.StringIO(stripped), delimiter=delimiter)
        for i, record in enumerate(reader, start=2):
            yield i, {k.strip(): v for k, v in record.items() if k is not None}
        return
    if stripped.startswith("[") or (stripped.startswith("{") and name.endswith(".json")):
        data = json.loads(stripped)
        rows = data.get("rows") if isinstance(data, dict) else data
        if not isinstance(rows, list):
            raise ValueError('JSON files must contain a list of rows or {"rows": [...]}')
        yield from enumerate(rows, start=1)
        return
    for i, line in enumerate(stripped.splitlines(), start=1):
        if line.strip():
            try:
                yield i, json.loads(line)
            except json.JSONDecodeError as error:
                yield i, ValueError(f"invalid JSON: {error.msg}")


def _cell_state(value):
    if isinstance(value, str) and value.strip()[:1] in ("{", "["):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            pass
    return value


def normalize_record(record, questions):
    if isinstance(record, Exception):
        raise record
    if not isinstance(record, dict):
        raise ValueError("each row must be an object")
    key = next((k for k in STATE_KEYS if k in record), None)
    if key is None:
        raise ValueError(f"missing state (use one of: {', '.join(STATE_KEYS)})")
    state = _cell_state(record[key])
    if state is None or (isinstance(state, str) and not state.strip()):
        raise ValueError("state is empty")
    answers = record.get("answers")
    if answers is None:
        answers = {k: v for k, v in record.items() if k in questions}
    if not isinstance(answers, dict):
        raise ValueError("answers must be an object keyed by question id")
    targets = {}
    for qid, value in answers.items():
        if qid not in questions:
            raise ValueError(f"answer for unknown question {qid!r}")
        if value is None or (isinstance(value, str) and not value.strip()):
            continue
        try:
            targets[qid] = answer_target(questions[qid], value)
        except (ValueError, TypeError) as error:
            raise ValueError(f"{qid}: {error}") from None
    if not targets:
        raise ValueError("row has no labeled questions")
    row = {"state": state, "targets": targets}
    split = str(record.get("split", "")).strip().lower()
    if split:
        if split not in SPLITS:
            raise ValueError(f"split must be train, val or test, got {split!r}")
        row["split"] = SPLITS[split]
    if record.get("id") not in (None, ""):
        row["id"] = str(record["id"])
    return row


def parse_rows(text, filename, questions):
    rows, errors = [], []
    try:
        for line, record in _records(text, filename):
            try:
                rows.append(normalize_record(record, questions))
            except (ValueError, TypeError, json.JSONDecodeError) as error:
                errors.append({"file": filename, "line": line, "error": str(error)})
    except (ValueError, csv.Error, json.JSONDecodeError) as error:
        errors.append({"file": filename, "line": 0, "error": str(error)})
    return rows, errors


def assign_splits(rows, questions, seed, has_test_file, val_frac=0.1, test_frac=0.1):
    """Stratified, deterministic split for rows without an explicit split field."""
    free = [r for r in rows if "split" not in r]
    has_test = has_test_file or any(r.get("split") == "test" for r in rows)
    first = next(iter(questions))
    rng = random.Random(seed)
    rng.shuffle(free)
    free.sort(key=lambda r: str(argmax(r["targets"][first])) if first in r["targets"] else "~")
    golden = (math.sqrt(5) - 1) / 2
    for j, row in enumerate(free):
        u = (j * golden) % 1.0
        if not has_test and u < test_frac:
            row["split"] = "test"
        elif u < (0 if has_test else test_frac) + val_frac:
            row["split"] = "val"
        else:
            row["split"] = "train"
    for needed in ("val", "test"):
        if not any(r["split"] == needed for r in rows):
            train = [r for r in rows if r["split"] == "train"]
            if len(train) < 3:
                raise ValueError("Not enough rows to create train, validation and test splits")
            train[-1]["split"] = needed


def label_counts(rows, questions):
    counts = {}
    for qid, qdef in questions.items():
        labels = option_labels(qdef)
        per = {s: {label: 0 for label in labels} for s in ("train", "val", "test")}
        for row in rows:
            if qid in row["targets"]:
                per[row["split"]][labels[argmax(row["targets"][qid])]] += 1
        counts[qid] = per
    return counts


def create_dataset(
    name,
    questions,
    train_text,
    train_name,
    test_text=None,
    test_name=None,
    seed=13,
    workspace=WORKSPACE,
    example=None,
):
    questions = validate_questions(questions)
    rows, errors = parse_rows(train_text, train_name, questions)
    if test_text:
        test_rows, test_errors = parse_rows(test_text, test_name, questions)
        for row in test_rows:
            row["split"] = "test"
        rows += test_rows
        errors += test_errors
    if len(rows) < 10:
        detail = f" First error: line {errors[0]['line']}: {errors[0]['error']}" if errors else ""
        raise ValueError(f"Need at least 10 valid labeled rows, found {len(rows)}.{detail}")
    assign_splits(rows, questions, seed, bool(test_text))
    for i, row in enumerate(rows):
        row.setdefault("id", str(i))
    digest = hashlib.sha256(
        json.dumps([questions, rows], sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()
    dataset_id = f"{slugify(name, 'dataset')}-{digest[:8]}"
    path = workspace / "datasets" / dataset_id
    if path.exists():
        raise ValueError(f"This exact dataset already exists as {dataset_id}")
    path.mkdir(parents=True)
    write_json(path / "questions.json", questions)
    with open(path / "rows.jsonl", "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    counts = {s: sum(r["split"] == s for r in rows) for s in ("train", "val", "test")}
    meta = {
        "id": dataset_id,
        "name": name,
        "example": example,
        "created": now(),
        "seed": seed,
        "sha256": digest,
        "files": {"train": train_name, "test": test_name},
        "rows": counts,
        "decisions": {s: sum(len(r["targets"]) for r in rows if r["split"] == s) for s in counts},
        "labels": label_counts(rows, questions),
        "errors": errors[:100],
        "error_count": len(errors),
    }
    write_json(path / "meta.json", meta)
    return meta


def load_dataset(dataset_id, workspace=WORKSPACE):
    path = workspace / "datasets" / check_id(dataset_id)
    questions = read_json(path / "questions.json")
    if questions is None:
        raise FileNotFoundError(f"Dataset {dataset_id} does not exist")
    with open(path / "rows.jsonl") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return questions, rows, read_json(path / "meta.json", {})


def analyze_dataset(dataset_id, model_dir, workspace=WORKSPACE):
    """Token budget report: truncated states, clipped option labels, thin classes."""
    Tokenizer = laya_mlx_module("tokenizer").Tokenizer

    questions, rows, meta = load_dataset(dataset_id, workspace)
    tok = Tokenizer(Path(model_dir) / "tokenizer")
    cfg = read_json(Path(model_dir) / "rl_agent_config.json")
    max_len, head_len = cfg.get("max_len", 512), cfg.get("head_max_len", 192)
    state_tokens = [
        len(tok(serialize_state(r["state"]).replace(tok.mask_token, " "))["input_ids"])
        for r in rows
    ]
    report = {
        "model_dir": str(model_dir),
        "max_len": max_len,
        "head_max_len": head_len,
        "state_tokens": {
            "p50": percentile(state_tokens, 0.5),
            "p95": percentile(state_tokens, 0.95),
            "max": max(state_tokens),
        },
        "questions": {},
        "warnings": [],
    }
    for qid, qdef in questions.items():
        q = internal_question(qdef)
        options = render_options(q)
        ids, markers = build_prefix(tok, q, head_len)
        room = max(0, max_len - len(ids) - 1)
        full = [1 + min(48, len(tok(" " + o)["input_ids"])) for o in options]
        used = [b - a for a, b in zip(markers, markers[1:] + [len(ids) - 1])]
        clipped = [option_labels(qdef)[i] for i, (f, u) in enumerate(zip(full, used)) if u < f]
        lost = sum(m >= max_len for m in markers)
        labeled = [n for r, n in zip(rows, state_tokens) if qid in r["targets"]]
        truncated = sum(n > room for n in labeled)
        report["questions"][qid] = {
            "prefix_tokens": len(ids),
            "state_room": room,
            "labeled_rows": len(labeled),
            "truncated_rows": truncated,
            "options": len(options),
            "clipped_options": clipped,
            "lost_options": lost,
            "tokens_per_option": round(sum(used) / max(1, len(used)), 1),
        }
        if lost:
            report["warnings"].append(
                f"{qid}: {lost} options do not fit the {max_len}-token window at all. "
                "Reduce the number of labels or shorten their descriptions."
            )
        if clipped:
            report["warnings"].append(
                f"{qid}: {len(clipped)}/{len(options)} option texts are clipped to about "
                f"{min(used)} tokens by the {head_len}-token option budget, so similar labels "
                "can become indistinguishable. Fine-tuning helps; shorter criteria help more."
            )
        if labeled and truncated / len(labeled) > 0.02:
            report["warnings"].append(
                f"{qid}: {truncated} of {len(labeled)} rows ({truncated / len(labeled):.0%}) are "
                f"longer than the {room} state tokens left after the question; their endings are "
                "silently cut. Put the decisive text first, shorten states, or use the 1,024-token "
                "multilingual model."
            )
        train_counts = meta.get("labels", {}).get(qid, {}).get("train", {})
        thin = [label for label, n in train_counts.items() if 0 < n < 8]
        missing = [label for label, n in train_counts.items() if n == 0]
        if thin:
            report["warnings"].append(
                f"{qid}: {len(thin)} labels have fewer than 8 training examples "
                f"({', '.join(thin[:6])}{' ...' if len(thin) > 6 else ''})."
            )
        if missing and qdef["type"] == "choice":
            report["warnings"].append(
                f"{qid}: {len(missing)} labels never appear in training "
                f"({', '.join(missing[:6])}{' ...' if len(missing) > 6 else ''})."
            )
        total = sum(train_counts.values())
        if total and max(train_counts.values()) / total > 0.7 and qdef["type"] != "score":
            report["warnings"].append(
                f"{qid}: the most common label covers {max(train_counts.values()) / total:.0%} "
                "of training rows. Consider class_weighting = balanced."
            )
    test_decisions = meta.get("decisions", {}).get("test", 0)
    if test_decisions < 200:
        half = 1.96 * math.sqrt(0.25 / max(1, test_decisions))
        report["warnings"].append(
            f"The test split has {test_decisions} decisions, so accuracy is only known to about "
            f"±{half:.0%}. Add more labeled test rows for decisions you rely on."
        )
    return report




def encode_items(tok, cfg, rows, questions, rng=None, shuffle=False, weights=None):
    """Tokenize (row, question) pairs; shuffled choice options keep targets aligned."""
    max_len, head_len = cfg.get("max_len", 512), cfg.get("head_max_len", 192)
    internal = {qid: internal_question(q) for qid, q in questions.items()}
    items, skipped = [], 0
    for index, row in enumerate(rows):
        for qid, target in row["targets"].items():
            q, k = internal[qid], len(target)
            order = list(range(k))
            if shuffle and q["t"] == "choice" and rng is not None:
                rng.shuffle(order)
            ids, markers = build_sequence(tok, row["state"], q, max_len, head_len, order)
            if len(markers) != k:
                skipped += 1
                continue
            label = argmax(target)
            items.append(
                {
                    "ids": ids,
                    "markers": markers,
                    "qtype": QTYPES[q["t"]],
                    "target": [target[i] for i in order],
                    "weight": weights.get((qid, label), 1.0) if weights else 1.0,
                    "key": (index, qid),
                }
            )
    return items, skipped


def class_weights(rows, questions):
    weights = {}
    for qid in questions:
        counts = {}
        for row in rows:
            if qid in row["targets"]:
                label = argmax(row["targets"][qid])
                counts[label] = counts.get(label, 0) + 1
        total = sum(counts.values())
        for label, n in counts.items():
            weights[(qid, label)] = min(5.0, max(0.2, total / (len(counts) * n)))
    return weights


def make_batches(items, batch_size, rng, shuffle=True):
    """Length-bucketed batches: sort within large windows, then shuffle the batches."""
    order = list(range(len(items)))
    if shuffle:
        rng.shuffle(order)
    window = batch_size * 32
    batches = []
    for start in range(0, len(order), window):
        part = sorted(order[start : start + window], key=lambda i: len(items[i]["ids"]))
        batches += [part[j : j + batch_size] for j in range(0, len(part), batch_size)]
    if shuffle:
        rng.shuffle(batches)
    return batches
