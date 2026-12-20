"""Score-time policies. All time indices are zero-based, ages are post-decision."""
from bisect import bisect_left, insort_right
from collections import deque
from math import floor, inf, nextafter
import numpy as np

IF_START = 0.47554924050102915
AE_START = 5.232217579782607


def replay(scores, initial, W=720, alpha=.02, minimum=120, policy="pb", negative=None):
    """PB admits strict non-alerts. All admits every score. Oracle uses true negatives."""
    x = np.asarray(scores, dtype=np.float64)
    if x.ndim != 1 or not np.isfinite(x).all() or not np.isfinite(initial):
        raise ValueError("Finite binary64 scores and initial threshold required")
    if not (1 <= minimum <= W and 0 < alpha < 1 and policy in ("pb","all","oracle","static")):
        raise ValueError("Invalid policy or parameters")
    if policy == "oracle":
        negative = np.asarray(negative, dtype=bool)
        if negative.shape != x.shape:
            raise ValueError("Oracle needs a matched negative mask")
    n = len(x)
    cutoff = np.empty(n)
    admission = np.zeros(n, bool)
    age = np.full(n, -1, dtype=np.int32)
    fifo, ordered = deque(), []
    ranks = [max(1, floor(alpha*i)) for i in range(W+1)]
    before = after = 0
    boundary = None
    h = float(initial)
    for i, score in enumerate(x.tolist()):
        cutoff[i] = h
        if (score < h if policy == "pb" else policy == "all" or
                (policy == "oracle" and negative[i])):
            admission[i] = True
            if boundary is not None and score == boundary:
                before += 1
            if len(fifo) == W:
                old, _ = fifo.popleft()
                ordered.pop(bisect_left(ordered, old))
            fifo.append((score, i))
            insort_right(ordered, score)
            m = len(ordered)
            if m >= minimum:
                boundary = ordered[-ranks[m]]
                after += int(score == boundary)
                h = nextafter(boundary, inf)
        if fifo:
            age[i] = i - fifo[0][1]
    occupancy = np.minimum(np.cumsum(admission), W)
    if policy == "pb" and (np.any(np.diff(cutoff) > 0) or (n and h > cutoff[-1])):
        raise ArithmeticError("Non-increasing threshold invariant failed")
    return dict(threshold=cutoff, alert=x >= cutoff, admitted=admission, age=age,
                full=occupancy == W, occupancy=occupancy, terminal=h,
                tied_before=before, selected_after=after)


def age_summary(path):
    a = path["age"][path["full"]]
    return dict(age_mean=float(a.mean()) if a.size else None,
                age_median=float(np.median(a)) if a.size else None,
                age_max=int(a.max()) if a.size else None)

