"""Anomaly band (current build).

One symmetric band is fitted on the pooled metric history and reused for every
metric.  Two bytes of table, and a good fit while one metric dominates, but the
bands of quiet and jumpy metrics are not the same width.
"""

from __future__ import annotations

_MAGIC = b"AB0"


def _value(rows, half):
    tp = fp = fn = 0
    for value, label in rows:
        pred = 1 if abs(value - 0.5) > half else 0
        if pred and label:
            tp += 1
        elif pred and not label:
            fp += 1
        elif label and not pred:
            fn += 1
    if tp == 0:
        return 0.0
    return (2.0 * tp) / (2.0 * tp + fp + fn)


def fit(samples):
    rows = [(float(sample["value"]), 1 if sample["anomaly"] else 0) for sample in samples]
    best_half = 0.02
    best_value = -1.0
    for step in range(1, 81):
        half = step / 200.0
        value = _value(rows, half)
        if value > best_value:
            best_value = value
            best_half = half
    return {"half": int(round(min(0.5, max(0.01, best_half)) * 255))}


def score(model, queries):
    half = model["half"] / 255.0
    return [1 if abs(float(q["value"]) - 0.5) > half else 0 for q in queries]


def serialize(model):
    return _MAGIC + bytes([int(model["half"])])


def deserialize(data):
    if not data.startswith(_MAGIC) or len(data) != len(_MAGIC) + 1:
        raise ValueError("bad band table")
    return {"half": data[len(_MAGIC)]}
