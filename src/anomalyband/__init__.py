"""Anomaly band (per-metric build).

Quiet and jumpy metrics do not share one width: each metric gets its own
half-width fitted on its own history, and every half-width is stored as a
single byte.  The table is magic + metric count + fallback + one byte per
metric, so fourteen metrics cost 19 bytes, well under the 40-byte ceiling.

Two safeguards keep the per-metric fit honest:

* the F1 objective is smoothed over a small window of neighbouring
  candidate widths, so a lucky step in the sample cannot win on noise;
* each per-metric estimate is shrunk toward the pooled estimate in
  proportion to its sample size, so a metric with little history stays
  near the fleet-wide width instead of chasing its own jitter.

Metrics never seen during fitting fall back to the pooled half-width.
"""

from __future__ import annotations

from bisect import bisect_right

_MAGIC = b"AB1"
_CENTER = 0.5
_STEPS = 128  # candidate half-widths are step/255 for step in 1..127
_SMOOTH = 3  # average the objective over this many neighbouring steps
_SHRINK = 25.0  # pseudo-sample weight of the pooled estimate


def _f1(pos, neg, half):
    fn = bisect_right(pos, half)
    tp = len(pos) - fn
    fp = len(neg) - bisect_right(neg, half)
    if tp == 0:
        return 0.0
    return (2.0 * tp) / (2.0 * tp + fp + fn)


def _best_half(rows):
    pos = sorted(value for value, label in rows if label)
    neg = sorted(value for value, label in rows if not label)
    best_half = 0.02
    best_value = -1.0
    for step in range(1, _STEPS):
        value = 0.0
        for offset in range(-_SMOOTH, _SMOOTH + 1):
            neighbour = step + offset
            if 1 <= neighbour < _STEPS:
                value += _f1(pos, neg, neighbour / 255.0)
        if value > best_value:
            best_value = value
            best_half = step / 255.0
    return best_half


def _quantize(half):
    return int(round(min(0.5, max(0.004, half)) * 255))


def fit(samples):
    per_metric = {}
    pooled = []
    for sample in samples:
        row = (abs(float(sample["value"]) - _CENTER), 1 if sample["anomaly"] else 0)
        pooled.append(row)
        per_metric.setdefault(int(sample["metric"]), []).append(row)
    fallback = _best_half(pooled)
    width = (max(per_metric) + 1) if per_metric else 0
    halves = []
    for metric in range(width):
        rows = per_metric.get(metric)
        if rows:
            n = len(rows)
            half = (n * _best_half(rows) + _SHRINK * fallback) / (n + _SHRINK)
        else:
            half = fallback
        halves.append(half)
    return {"halves": [_quantize(h) for h in halves], "fallback": _quantize(fallback)}


def _half_for(model, metric):
    halves = model["halves"]
    if 0 <= metric < len(halves):
        return halves[metric] / 255.0
    return model["fallback"] / 255.0


def score(model, queries):
    return [
        1 if abs(float(q["value"]) - _CENTER) > _half_for(model, int(q["metric"])) else 0
        for q in queries
    ]


def serialize(model):
    halves = model["halves"]
    return _MAGIC + bytes([len(halves), int(model["fallback"])]) + bytes(int(h) for h in halves)


def deserialize(data):
    if not data.startswith(_MAGIC) or len(data) < len(_MAGIC) + 2:
        raise ValueError("bad band table")
    count = data[len(_MAGIC)]
    fallback = data[len(_MAGIC) + 1]
    body = data[len(_MAGIC) + 2:]
    if len(body) != count:
        raise ValueError("bad band table")
    return {"halves": list(body), "fallback": fallback}
