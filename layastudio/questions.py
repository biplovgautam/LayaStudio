"""Questions and their answers: validation, option labels, and reading a label in
any of the spellings a dataset may use.
"""

import json
import math
import re

from .core import QTYPES


def internal_question(qdef):
    """A question in the model's internal form ({"t", "ins", "crit"}), or ValueError.

    The rules and messages of laya_mlx's Agent._to_internal (laya-mlx, Apache-2.0,
    github.com/mizorewww/laya-mlx), adapted here because that module imports MLX, which
    only Apple silicon has, and datasets are made on every machine. tests/test_engine.py
    checks the two agree wherever laya_mlx can be imported.
    """
    if not isinstance(qdef, dict):
        raise ValueError("Each question must be a dictionary")
    kind = qdef.get("type")
    if kind not in QTYPES:
        raise ValueError(f"Unknown question type {kind!r}; expected choice, score, or noul")
    if "instructions" not in qdef:
        raise ValueError("Question is missing instructions")
    criteria = qdef.get("criteria")
    if kind == "choice":
        if isinstance(criteria, list):
            if not all(isinstance(c, str) for c in criteria):
                raise ValueError("Choice labels must be strings")
            if len(set(criteria)) != len(criteria):
                raise ValueError("Choice labels must be unique")
            criteria = dict.fromkeys(criteria)
        if not isinstance(criteria, dict) or not criteria:
            raise ValueError("Choice criteria must be a nonempty dictionary or list")
        if not all(isinstance(k, str) for k in criteria):
            raise ValueError("Choice labels must be strings")
    elif kind == "score":
        if not isinstance(criteria, list) or not criteria:
            raise ValueError("Score criteria must be a nonempty list")
    elif criteria is not None and not isinstance(criteria, dict):
        raise ValueError("Noul criteria must be a dictionary with false/true descriptions")
    instructions = qdef["instructions"]
    if not isinstance(instructions, str):
        instructions = json.dumps(instructions)
    return {"t": kind, "ins": instructions, "crit": criteria}


def option_labels(qdef):
    """Answer names in the model's option order: criteria keys, level indices, false/true."""
    if qdef["type"] == "choice":
        return list(qdef["criteria"])
    if qdef["type"] == "score":
        return [str(i) for i in range(len(qdef["criteria"]))]
    return ["false", "true"]


def option_names(qdef):
    """Human-readable names for reports: level text for score questions."""
    if qdef["type"] == "score":
        return [
            f"{i}: {c}" if isinstance(c, str) else str(i) for i, c in enumerate(qdef["criteria"])
        ]
    return option_labels(qdef)


def validate_questions(questions):
    if isinstance(questions, str):
        questions = json.loads(questions)
    if not isinstance(questions, dict) or not questions:
        raise ValueError("questions must be a non-empty JSON object keyed by question id")
    for qid, qdef in questions.items():
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", qid):
            raise ValueError(f"Question id {qid!r} must use letters, digits, '_', '.' or '-'")
        try:
            internal_question(qdef)
        except ValueError as error:
            raise ValueError(f"Question {qid!r}: {error}") from None
    return questions


def resolve_label(qdef, value):
    """Map one answer value to an option index, accepting the forgiving spellings people use."""
    kind, labels = qdef["type"], option_labels(qdef)
    if kind == "choice":
        text = str(value)
        if text in labels:
            return labels.index(text)
        folded = [
            i for i, label in enumerate(labels) if label.strip().lower() == text.strip().lower()
        ]
        if len(folded) == 1:
            return folded[0]
        shown = ", ".join(labels[:8]) + (" ..." if len(labels) > 8 else "")
        raise ValueError(f"unknown label {text!r} (expected one of: {shown})")
    if kind == "score":
        if isinstance(value, bool):
            raise ValueError("score answers must be a level index, not true/false")
        if isinstance(value, (int, float)) and float(value).is_integer():
            index = int(value)
        else:
            text = str(value).strip()
            match = re.fullmatch(r"(?:level\s*)?(\d+)", text, re.IGNORECASE)
            levels = [str(c).strip().lower() for c in qdef["criteria"]]
            if match:
                index = int(match.group(1))
            elif text.lower() in levels:
                index = levels.index(text.lower())
            else:
                raise ValueError(f"unknown score level {value!r}")
        if not 0 <= index < len(labels):
            raise ValueError(f"score level {index} is outside 0..{len(labels) - 1}")
        return index
    if isinstance(value, bool):
        return int(value)
    text = str(value).strip().lower()
    if text in ("true", "yes", "y", "t", "1"):
        return 1
    if text in ("false", "no", "n", "f", "0"):
        return 0
    raise ValueError(f"noul answers must be true/false or a probability, got {value!r}")


def answer_target(qdef, value):
    """Return the gold distribution over options. Dicts are soft labels (e.g. from annotators)."""
    n = len(option_labels(qdef))
    if isinstance(value, str) and value.strip().startswith("{"):
        value = json.loads(value)
    if isinstance(value, dict):
        probs = [0.0] * n
        for key, p in value.items():
            p = float(p)
            if not math.isfinite(p) or p < 0:
                raise ValueError(f"soft label probability for {key!r} must be >= 0")
            probs[resolve_label(qdef, key)] += p
        total = sum(probs)
        if total <= 0:
            raise ValueError("soft label probabilities sum to zero")
        return [p / total for p in probs]
    if qdef["type"] == "noul" and not isinstance(value, bool):
        try:
            p = float(value)
        except (TypeError, ValueError):
            p = None
        if p is not None and not (isinstance(value, str) and value.strip() in ("0", "1")):
            if not 0.0 <= p <= 1.0:
                raise ValueError("noul probability must be between 0 and 1")
            return [1.0 - p, p]
    target = [0.0] * n
    target[resolve_label(qdef, value)] = 1.0
    return target


def argmax(values):
    return max(range(len(values)), key=values.__getitem__)
