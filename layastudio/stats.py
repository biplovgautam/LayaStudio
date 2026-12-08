"""The numbers a run reports: calibration (temperatures, ECE), accuracy with Wilson
intervals, the exact McNemar test, and the base-vs-fine-tuned comparison.
"""

import math

from .core import QTYPES, temp_bucket
from .questions import argmax, option_labels, option_names


def percentile(values, q):
    if not values:
        return 0
    values = sorted(values)
    return values[min(len(values) - 1, int(round(q * (len(values) - 1))))]


def nll_at(triples, temperature):
    import numpy as np

    total = 0.0
    for _, z, t in triples:
        z = z / temperature
        z = z - z.max()
        total -= float((t * (z - np.log(np.exp(z).sum()))).sum())
    return total / max(1, len(triples))


def fit_temperature(triples, lo=0.5, hi=5.0):
    """Golden-section search on 1/T (NLL is convex in inverse temperature)."""
    a, b = 1 / hi, 1 / lo
    g = (math.sqrt(5) - 1) / 2
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = nll_at(triples, 1 / c), nll_at(triples, 1 / d)
    for _ in range(40):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = nll_at(triples, 1 / c)
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = nll_at(triples, 1 / d)
    return 1 / ((a + b) / 2)


def calibrate(triples, base_cfg, min_bucket=30):
    """Fit per-type and per-(type, option-count) temperatures on validation logits."""
    temperature = list(base_cfg.get("temperature", [1.0, 1.0, 1.0]))
    by_options = dict(base_cfg.get("temperature_by_options", {}))
    fitted_types = set()
    for qtype in range(3):
        sel = [t for t in triples if t[0] == qtype]
        if len(sel) >= 10:
            temperature[qtype] = round(fit_temperature(sel), 4)
            fitted_types.add(qtype)
    names = {v: k for k, v in QTYPES.items()}
    by_options = {
        key: value
        for key, value in by_options.items()
        if QTYPES.get(key.split(":")[0]) not in fitted_types
    }
    buckets = {}
    for triple in triples:
        buckets.setdefault(temp_bucket(triple[0], len(triple[1])), []).append(triple)
    for key, sel in buckets.items():
        if len(sel) >= min_bucket:
            by_options[key] = round(fit_temperature(sel), 4)
    return temperature, by_options, sorted(names[t] for t in fitted_types)


def ece(conf, correct, bins=10):
    if not conf:
        return float("nan")
    total = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        sel = [i for i, c in enumerate(conf) if lo < c <= hi or (b == 0 and c == 0)]
        if sel:
            total += (
                len(sel)
                / len(conf)
                * abs(
                    sum(conf[i] for i in sel) / len(sel) - sum(correct[i] for i in sel) / len(sel)
                )
            )
    return total


def calibrated_ece(triples, temperature, by_options):
    import numpy as np

    conf, correct = [], []
    for qtype, z, t in triples:
        scale = by_options.get(temp_bucket(qtype, len(z)), temperature[qtype])
        p = np.exp(z / scale - (z / scale).max())
        p /= p.sum()
        conf.append(float(p.max()))
        correct.append(float(int(p.argmax()) == int(np.argmax(t))))
    return ece(conf, correct)




def wilson(correct, n, z=1.96):
    if n == 0:
        return [0.0, 0.0]
    p = correct / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [max(0.0, center - half), min(1.0, center + half)]


def probabilities(qdef, answer):
    if qdef["type"] == "choice":
        return [answer["probabilities"][label] for label in option_labels(qdef)]
    if qdef["type"] == "score":
        return [answer["probabilities"][str(i)] for i in range(len(qdef["criteria"]))]
    return [1.0 - answer["noul"], answer["noul"]]


THRESHOLDS = [round(0.5 + 0.05 * i, 2) for i in range(10)]


def metrics(records, qdef=None):
    n = len(records)
    if not n:
        return {"n": 0}
    top = [max(r["p"]) for r in records]
    pred = [argmax(r["p"]) for r in records]
    gold = [argmax(r["gold"]) for r in records]
    correct = [int(a == b) for a, b in zip(pred, gold)]
    result = {
        "n": n,
        "accuracy": sum(correct) / n,
        "accuracy_ci95": wilson(sum(correct), n),
        "nll": sum(
            -sum(g * math.log(max(p, 1e-6)) for p, g in zip(r["p"], r["gold"])) for r in records
        )
        / n,
        "brier": sum(sum((p - g) ** 2 for p, g in zip(r["p"], r["gold"])) for r in records) / n,
        "ece": ece(top, correct),
        "mean_confidence": sum(top) / n,
        "coverage": [
            {
                "threshold": t,
                "coverage": sum(c >= t for c in top) / n,
                "accuracy": (
                    sum(k for c, k in zip(top, correct) if c >= t)
                    / max(1, sum(c >= t for c in top))
                ),
            }
            for t in THRESHOLDS
        ],
    }
    if qdef is not None:
        names = option_names(qdef)
        k = len(names)
        matrix = [[0] * k for _ in range(k)]
        for a, b in zip(gold, pred):
            matrix[a][b] += 1
        f1s = []
        for c in range(k):
            tp = matrix[c][c]
            fp = sum(matrix[r][c] for r in range(k)) - tp
            fn = sum(matrix[c]) - tp
            if tp + fp + fn:
                f1s.append(2 * tp / (2 * tp + fp + fn))
        result.update(labels=names, confusion=matrix, macro_f1=sum(f1s) / max(1, len(f1s)))
        if qdef["type"] == "score":
            levels = range(k)
            result["mae"] = (
                sum(
                    abs(
                        sum(i * p for i, p in zip(levels, r["p"]))
                        - sum(i * g for i, g in zip(levels, r["gold"]))
                    )
                    for r in records
                )
                / n
            )
            result["within_one"] = sum(abs(a - b) <= 1 for a, b in zip(pred, gold)) / n
    return result


def mcnemar(b, c):
    """Exact two-sided McNemar test on discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2**n
    return min(1.0, 2 * tail)


def compare(base, tuned):
    def paired(qid=None):
        index = {(r["row"], r["qid"]): r for r in base["records"]}
        b = c = 0
        for r in tuned["records"]:
            if qid and r["qid"] != qid:
                continue
            other = index.get((r["row"], r["qid"]))
            if other is None:
                continue
            gold = argmax(r["gold"])
            was, now_ = argmax(other["p"]) == gold, argmax(r["p"]) == gold
            b += was and not now_
            c += now_ and not was
        return {"fixed": c, "broken": b, "p_value": mcnemar(b, c)}

    def summary(report):
        keys = (
            "n",
            "accuracy",
            "accuracy_ci95",
            "macro_f1",
            "nll",
            "brier",
            "ece",
            "mae",
            "within_one",
        )
        return {
            "overall": {k: report["overall"].get(k) for k in keys if k in report["overall"]},
            "questions": {
                q: {k: m.get(k) for k in keys if k in m} for q, m in report["questions"].items()
            },
            "latency_ms": report["latency_ms"],
        }

    return {
        "base": {"model": base["model"], **summary(base)},
        "finetuned": {"model": tuned["model"], **summary(tuned)},
        "paired": {"overall": paired(), **{q: paired(q) for q in tuned["questions"]}},
    }
