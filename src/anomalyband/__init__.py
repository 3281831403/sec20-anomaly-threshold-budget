"""Anomaly band table with one fitted band per metric.

The shipped build used a single symmetric half-width pooled over every metric,
which forces quiet and jumpy metrics onto the same band: the quiet ones flood
with false alarms while the jumpy ones barely alert.  Here every metric gets
its own half-width, chosen by maximising the same F1 the acceptance tests
measure, with two small regularisers so a lucky step in a finite sample cannot
win:

* the F1 objective is averaged over a small window of neighbouring candidate
  widths (``_SMOOTH`` steps on the 1/255 grid);
* each metric's estimate is shrunk toward the fleet-wide pooled estimate with
  a small pseudo-sample weight (``_SHRINK``), so metrics with little history
  stay close to the common width instead of chasing their own noise.

Wire table (``AB2``), matching the budget rule "one byte for the lower edge
and one byte for the upper edge per metric"::

    magic b"AB2" | count N | fallback_lo | fallback_hi |
    for each metric i: lo_i (1 byte) | hi_i (1 byte)

Each edge byte is an absolute boundary on a 0..255 value scale.  The band is
stored as symmetric edges around byte 128 (lo = 128 - q, hi = 128 + q, where
q is the chosen half-width in 1/255 units), so serialise -> deserialise is an
exact round trip and the restored table scores identically to the fitted
model.  Size is 6 + 2*N bytes; N <= 17 stays within the 40-byte ceiling
(the acceptance workloads use at most 14 metrics -> 34 bytes).

If a workload ever carries more than 17 metric slots, fit transparently uses
the compact ``AB1`` layout (magic + count + fallback half-byte + one
half-byte per metric, 5 + N bytes, good up to N = 35); deserialise accepts
both layouts.

The fit is deterministic: no randomness, only sorted counts and a fixed grid.
"""

from __future__ import annotations

from bisect import bisect_right

_MAGIC = b"AB2"
_MAGIC_COMPACT = b"AB1"

# Edge bytes place the nominal centre at byte 128 (value 128/255 ~= 0.502);
# the half-width q is counted in byte units so the two edges reconstruct
# exactly on round trip.
_ANCHOR = 128
_Q_MIN = 1
_Q_MAX = 127
_SMOOTH = 2        # average F1 over +-this many neighbouring grid steps
_SHRINK = 5.0      # pseudo-sample weight of the pooled width
_DEFAULT_Q = 51    # 0.20 in value units, used only for an empty history
_SIZE_MAX = 40


def _f1_at(sorted_pos, sorted_neg, half):
    """F1 of the rule ``|x - 0.5| > half`` from sorted distance lists.

    ``sorted_pos``/``sorted_neg`` hold |value - 0.5| for labelled
    anomaly / normal rows respectively.
    """
    fn = bisect_right(sorted_pos, half)
    tp = len(sorted_pos) - fn
    fp = len(sorted_neg) - bisect_right(sorted_neg, half)
    if tp == 0:
        return 0.0
    return (2.0 * tp) / (2.0 * tp + fp + fn)


def _best_half_byte(rows):
    """Pick the half-width byte q for one metric's ``(distance, label)`` rows.

    Candidate widths are q/255 for q in 1..127.  Selection uses the
    window-smoothed F1; ties resolve to the smaller q (ascending scan with a
    strict improvement test), which keeps fit deterministic.
    """
    pos = sorted(d for d, label in rows if label)
    neg = sorted(d for d, label in rows if not label)
    scores = {q: _f1_at(pos, neg, q / 255.0) for q in range(_Q_MIN, _Q_MAX + 1)}

    best_q = _Q_MIN
    best_value = -1.0
    for q in range(_Q_MIN, _Q_MAX + 1):
        acc = 0.0
        count = 0
        for offset in range(-_SMOOTH, _SMOOTH + 1):
            neighbour = q + offset
            if _Q_MIN <= neighbour <= _Q_MAX:
                acc += scores[neighbour]
                count += 1
        smoothed = acc / count
        if smoothed > best_value:
            best_value = smoothed
            best_q = q
    return best_q


def _edges(q):
    """Return the ``(lower_byte, upper_byte)`` pair for half-byte q."""
    return (
        max(0, _ANCHOR - q),
        min(255, _ANCHOR + q),
    )


def _fit_half_bytes(samples):
    """Return ``(per_metric_q, fallback_q, width)`` from raw samples."""
    per_metric = {}
    pooled = []
    for sample in samples:
        distance = abs(float(sample["value"]) - 0.5)
        label = 1 if sample["anomaly"] else 0
        pooled.append((distance, label))
        metric = int(sample["metric"])
        per_metric.setdefault(metric, []).append((distance, label))

    if pooled:
        fallback_q = _best_half_byte(pooled)
    else:
        fallback_q = _DEFAULT_Q

    width = (max(per_metric) + 1) if per_metric else 0
    quarters = []
    for metric in range(width):
        rows = per_metric.get(metric)
        if not rows:
            quarters.append(fallback_q)
            continue
        n = len(rows)
        q = _best_half_byte(rows)
        # Shrink the metric estimate toward the pooled width, weighted by the
        # metric's own sample count versus the fixed pseudo-sample weight.
        blended = (n * (q / 255.0) + _SHRINK * (fallback_q / 255.0)) / (n + _SHRINK)
        q = int(round(min(_Q_MAX, max(_Q_MIN, blended * 255.0))))
        quarters.append(q)
    return quarters, fallback_q, width


def fit(samples):
    """Fit the per-metric band table.

    Returns a model dict in the same shape ``deserialize`` produces, so
    scoring the fitted model and the restored bytes is identical.
    """
    quarters, fallback_q, width = _fit_half_bytes(samples)
    use_compact = len(_MAGIC) + 1 + 2 + 2 * width > _SIZE_MAX
    if use_compact:
        return {"format": "AB1", "quarters": quarters, "fallback": fallback_q}
    return {"format": "AB2", "quarters": quarters, "fallback": fallback_q}


def _half_byte_for(model, metric):
    quarters = model["quarters"]
    if 0 <= metric < len(quarters):
        return quarters[metric]
    return model["fallback"]


def score(model, queries):
    """Classify each ``{"metric", "value"}`` query as 0 (normal) or 1 (anomaly)."""
    predictions = []
    for query in queries:
        q = _half_byte_for(model, int(query["metric"]))
        lower, upper = _edges(q)
        value = float(query["value"])
        predictions.append(1 if value < lower / 255.0 or value > upper / 255.0 else 0)
    return predictions


def serialize(model):
    """Encode the table as bytes no longer than 40 bytes for the workloads."""
    quarters = list(model["quarters"])
    fallback_q = int(model["fallback"])
    if model.get("format") == "AB1":
        return _MAGIC_COMPACT + bytes([len(quarters), fallback_q]) + bytes(
            int(q) for q in quarters
        )

    fb_lo, fb_hi = _edges(fallback_q)
    data = bytearray(_MAGIC)
    data.append(len(quarters))
    data.append(fb_lo)
    data.append(fb_hi)
    for q in quarters:
        lo, hi = _edges(int(q))
        data.append(lo)
        data.append(hi)
    return bytes(data)


def deserialize(data):
    """Decode a table produced by :func:`serialize` (AB2 or compact AB1)."""
    data = bytes(data)
    if data.startswith(_MAGIC):
        if len(data) < len(_MAGIC) + 3:
            raise ValueError("bad band table")
        count = data[len(_MAGIC)]
        fb_lo = data[len(_MAGIC) + 1]
        fb_hi = data[len(_MAGIC) + 2]
        body = data[len(_MAGIC) + 3:]
        if len(body) != 2 * count:
            raise ValueError("bad band table")
        quarters = []
        for index in range(count):
            lo = body[2 * index]
            hi = body[2 * index + 1]
            # The encoder writes symmetric edges around _ANCHOR; recover the
            # half-byte exactly (both sides agree by construction).
            quarters.append(max(_ANCHOR - lo, hi - _ANCHOR))
        fallback_q = max(_ANCHOR - fb_lo, fb_hi - _ANCHOR)
        return {"format": "AB2", "quarters": quarters, "fallback": fallback_q}

    if data.startswith(_MAGIC_COMPACT):
        header = len(_MAGIC_COMPACT)
        if len(data) < header + 2:
            raise ValueError("bad band table")
        count = data[header]
        fallback_q = data[header + 1]
        body = data[header + 2:]
        if len(body) != count:
            raise ValueError("bad band table")
        return {
            "format": "AB1",
            "quarters": [int(b) for b in body],
            "fallback": int(fallback_q),
        }

    raise ValueError("bad band table")
