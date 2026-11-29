#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one JSON line per case from MAKEFUN_INPUT_DIR (default /input):
    {"timestamps": [...elapsed days...], "values": [...amplitudes...]}
and writes one JSON line per case to MAKEFUN_OUTPUT_DIR (default /output):
    {"label": <one of the five labels>, "onset_time": <number|null>}

Method (all in log10 amplitude, where level changes are multiplicative):
  1. Split off low "floor" readings logged while the machine is inactive
     (a large multiplicative gap in the sorted values, accepted only when
     the low group interleaves in time with the active readings or is a
     tight/drifting low cluster well below the active level -- never a
     plain level step, which has no internal gaps and no interleaving).
  2. Drop isolated sensor glitches from level estimation (they still count
     as readings for the insufficient-data rules when they fall inside an
     active period).
  3. Apply the insufficient-data rules A/B/C from the brief.
  4. Detect a change with three complementary fits over the active
     readings: a spike detector (elevation + recovery), a hinge fit
     (flat then rising, whose bend is the onset of a sustained rise) and
     a level-shift fit (a step to a persistent plateau).  The post-onset
     shape decides between spike / sustained rise / step; a departure
     that is only a short elevated tail is rule C (insufficient_data).
  5. Otherwise no_change.

Pure standard library, deterministic, O(n log n).  No network, no files
outside the input directory, no randomness.
"""

import json
import math
import os
import sys

LABELS = (
    "sustained_rise",
    "step_stable",
    "spike_recovery",
    "no_change",
    "insufficient_data",
)
CHANGES = ("sustained_rise", "step_stable", "spike_recovery")

# --- tunables (chosen from the dev examples + synthetic stress tests) ---
GAP_RATIO = 1.4        # sorted-value gap that may mark floor / active
FLOOR_RATIO = 3.5      # median(active)/median(floor) needed without overlap
FLOOR_INTERNAL_GAP = 1.5
GLITCH_DEX = 0.45      # log10 deviation from both neighbours = glitch
STEP_MIN_DEX = 0.045   # smallest level shift counted as a real step
STEP_MIN_Z = 5.0
HINGE_MIN_RISE_DEX = 0.08
HINGE_MIN_F = 25.0
RISE_END_DEX = 0.08    # late-post minus early-post level = still rising
SPIKE_MIN_DEX = 0.12
SPIKE_MIN_PEAK_DEX = 0.20
TAIL_MIN_DEX = 0.08


# --------------------------------------------------------------------------
# small numeric helpers (stdlib only)
# --------------------------------------------------------------------------

def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def quantile(xs, q):
    s = sorted(xs)
    if not s:
        return 0.0
    if len(s) == 1:
        return s[0]
    pos = q * (len(s) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def prefix_sums(xs):
    out = [0.0]
    for x in xs:
        out.append(out[-1] + x)
    return out


def linfit_sse(n, sx, sy, sxx, sxy, syy):
    """SSE of the best y ~ a + b*x line from raw sums (None if degenerate)."""
    if n < 3:
        return None
    den = n * sxx - sx * sx
    if den <= 1e-12:
        return None
    b = (n * sxy - sx * sy) / den
    a = (sy - b * sx) / n
    sse = syy - a * sy - b * sxy
    return max(sse, 0.0)


# --------------------------------------------------------------------------
# 1. floor (inactive) readings
# --------------------------------------------------------------------------

def split_floor(ts, vs):
    """Return (active_mask, floor_mask) over the original order.

    A floor group is a set of low values separated from the active values
    by a large multiplicative gap in the sorted values.  The split is
    accepted only when the low group interleaves in time with the active
    readings, or is well below the active level and internally gapped
    (a drifting floor), so a plain level step is never mistaken for a
    floor: a step's low group is one contiguous block with no internal
    gaps and no interleaving.
    """
    n = len(vs)
    order = sorted(range(n), key=lambda i: vs[i])
    sv = [vs[i] for i in order]
    # candidate gaps: ratio >= GAP_RATIO in the lower 70% of readings by
    # count (the median itself may sit inside the floor group when floor
    # readings are the majority, so it cannot be the cut)
    cands = []
    for i in range(n - 1):
        if sv[i] <= 0:
            continue
        ratio = sv[i + 1] / sv[i]
        if ratio >= GAP_RATIO and i < 0.7 * n:
            cands.append((ratio, i))
    if not cands:
        return [True] * n, [False] * n
    # largest ratio; ties -> lowest boundary (a sparse exponential rise
    # must not lose its early readings to a floor split)
    best_ratio, best_i = cands[0]
    for ratio, i in cands[1:]:
        if ratio > best_ratio + 1e-12 or (
            abs(ratio - best_ratio) <= 1e-12 and sv[i] < sv[best_i]
        ):
            best_ratio, best_i = ratio, i
    low_idx = set(order[: best_i + 1])
    high_idx = set(order[best_i + 1:])
    if len(low_idx) < 1 or len(high_idx) < 1:
        return [True] * n, [False] * n
    low_t = [ts[i] for i in sorted(low_idx)]
    high_t = [ts[i] for i in sorted(high_idx)]
    low_v = [vs[i] for i in sorted(low_idx)]
    high_v = [vs[i] for i in sorted(high_idx)]

    overlap = max(low_t) > min(high_t) and min(low_t) < max(high_t)
    ratio_med = median(high_v) / median(low_v) if median(low_v) > 0 else 0.0
    # the low group must sit well below the series' typical level (its
    # 75th percentile): this keeps a spike's baseline, or a step's lower
    # plateau, from being mistaken for a floor
    low_vs_typical = median(low_v) / quantile(vs, 0.75) if quantile(vs, 0.75) > 0 else 1.0
    # internal gaps inside the low group (a drifting / multi-level floor)
    slow = sorted(low_v)
    internal_gap = any(
        slow[j + 1] / slow[j] >= FLOOR_INTERNAL_GAP
        for j in range(len(slow) - 1)
        if slow[j] > 0
    )
    # guard against a sparsely sampled exponential rise: its low group
    # trends steeply upward in time while its high group spans much of
    # the series -- that is a rise, not a floor
    low_by_time = [vs[i] for i in sorted(low_idx, key=lambda i: ts[i])]
    k = max(1, len(low_by_time) // 3)
    first_med = median(low_by_time[:k])
    last_med = median(low_by_time[-k:])
    low_trend = (last_med / first_med) if first_med > 0 else 1.0
    total_span = ts[-1] - ts[0]
    high_span = max(high_t) - min(high_t)
    looks_like_rise = (
        high_span >= 0.2 * total_span and total_span > 0 and low_trend >= 2.0
    )
    accept = (overlap and low_vs_typical <= 0.5) or (
        ratio_med >= FLOOR_RATIO and internal_gap and not looks_like_rise
    )
    if not accept:
        return [True] * n, [False] * n
    active = [i not in low_idx for i in range(n)]
    floor = [i in low_idx for i in range(n)]
    return active, floor


# --------------------------------------------------------------------------
# 2. glitches
# --------------------------------------------------------------------------

def find_glitches(ta, ya):
    """Indices (into the active arrays) that are isolated sensor glitches.

    A glitch deviates far in log space from both neighbours while the
    neighbours agree with each other.  Only used to exclude points from
    level estimation; glitches still count as readings for rules A/B.
    """
    m = len(ya)
    bad = [False] * m
    for i in range(1, m - 1):
        if abs(ya[i - 1] - ya[i + 1]) < 0.20:
            d = abs(ya[i] - 0.5 * (ya[i - 1] + ya[i + 1]))
            if d > GLITCH_DEX:
                bad[i] = True
    return bad


def noise_sigma(ya, ta):
    """Robust point-noise scale (log10) from second differences.

    Second differences kill slow trends and cycles, so this measures the
    fast noise even when the series oscillates between operating levels.
    """
    d2 = []
    med_gap = median([ta[i + 1] - ta[i] for i in range(len(ta) - 1)]) or 1.0
    for i in range(1, len(ya) - 1):
        if ta[i + 1] - ta[i - 1] <= 5.0 * med_gap:
            d2.append(abs(ya[i + 1] - 2.0 * ya[i] + ya[i - 1]))
    if len(d2) < 5:
        return 0.03
    mad = median(d2)
    sig = mad / 0.6745 / math.sqrt(6.0)
    return max(sig, 0.005)


# --------------------------------------------------------------------------
# 3. change-point fits
# --------------------------------------------------------------------------

def valid_split_range(ta):
    """Split indices j that could be a confirmed change point: at least 6
    readings before spanning >= 10 days, and at least 7 at/after spanning
    >= 14 days (the brief's confirmation requirements).  A departure
    that only fits outside this range is a short tail, handled by rule C,
    never a confirmed change."""
    m = len(ta)
    lo = m
    hi = -1
    for j in range(m):
        if j >= 6 and ta[j - 1] - ta[0] >= 10.0:
            lo = min(lo, j)
        if m - j >= 7 and ta[-1] - ta[j] >= 14.0:
            hi = max(hi, j)
    return lo, hi


def best_step(ta, ya, sig):
    """Best level shift.  Returns (k, delta, z) or None.

    k = first index of the post group.  Score uses means (prefix sums);
    the winning split is re-checked with medians/quantiles by the caller.
    """
    m = len(ya)
    if m < 13:
        return None
    lo, hi = valid_split_range(ta)
    if lo > hi:
        return None
    ps = prefix_sums(ya)
    best = None
    for k in range(max(4, lo), min(m - 4, hi) + 1):
        n1, n2 = k, m - k
        mu1 = ps[k] / n1
        mu2 = (ps[m] - ps[k]) / n2
        delta = mu2 - mu1
        if delta <= 0:
            continue
        se = sig * math.sqrt(1.0 / n1 + 1.0 / n2)
        if se <= 0:
            continue
        z = delta / se
        if best is None or z > best[2]:
            best = (k, delta, z)
    return best


def hinge_sse_at(ta, ya, tau, j, pt, py, pt2, pty, py2):
    """SSE of the flat-then-rising hinge at tau, from prefix sums.

    Same regression form as best_hinge: y ~ a + b * max(0, t - tau).
    j is the index of the first reading at/after tau (caller iterates
    j in order, so no scan is needed here).
    """
    m = len(ta)
    n = m
    if j < 4 or m - j < 4:
        return None
    k = m - j
    su = (pt[n] - pt[j]) - k * tau
    suu = (pt2[n] - pt2[j]) - 2.0 * tau * (pt[n] - pt[j]) + k * tau * tau
    suy = (pty[n] - pty[j]) - tau * (py[n] - py[j])
    sx, sxx, sxy, sy, syy = su, suu, suy, py[n], py2[n]
    den = n * sxx - sx * sx
    if den <= 1e-12:
        return None
    b = (n * sxy - sx * sy) / den
    if b <= 0:
        return None
    a = (sy - b * sx) / n
    sse = syy - a * sy - b * sxy
    return max(sse, 0.0)


def flat_sse(ya):
    n = len(ya)
    if n < 3:
        return None
    mu = sum(ya) / n
    return sum((y - mu) ** 2 for y in ya)


def best_hinge_combined(ta, ya, va):
    """Onset of a sustained rise: the hinge bend that best fits BOTH the
    log scale and the linear scale, each normalised by its flat-model SSE.

    A log-only hinge is pulled early by pre-onset operating levels (a high
    phase sits on the rising line); a value-only hinge is pulled late by
    late acceleration (the steep tail dominates).  The two biases oppose,
    so the combined bend lands near the true departure.
    """
    m = len(ta)
    if m < 13:
        return None
    lo, hi = valid_split_range(ta)
    if lo > hi:
        return None
    fl = flat_sse(ya)
    fv = flat_sse(va)
    if not fl or not fv or fl <= 1e-12 or fv <= 1e-12:
        return None
    pt = prefix_sums(ta)
    py = prefix_sums(ya)
    pt2 = prefix_sums([t * t for t in ta])
    pty = prefix_sums([t * y for t, y in zip(ta, ya)])
    py2 = prefix_sums([y * y for y in ya])
    pv = prefix_sums(va)
    ptv = prefix_sums([t * v for t, v in zip(ta, va)])
    pv2 = prefix_sums([v * v for v in va])
    best = None
    for j in range(max(4, lo), min(m - 4, hi) + 1):
        tau = ta[j]
        sl = hinge_sse_at(ta, ya, tau, j, pt, py, pt2, pty, py2)
        sv = hinge_sse_at(ta, va, tau, j, pt, pv, pt2, ptv, pv2)
        if sl is None or sv is None:
            continue
        score = sl / fl + sv / fv
        if best is None or score < best[1]:
            best = (tau, score)
    return best[0] if best else None


def best_hinge(ta, ya):
    """Best flat-then-rising hinge (log scale).  Returns (tau, slope, rise, f, sse)."""
    m = len(ta)
    if m < 13:
        return None
    lo, hi = valid_split_range(ta)
    if lo > hi:
        return None
    # prefix sums for t, y, t^2, t*y, y^2
    pt = prefix_sums(ta)
    py = prefix_sums(ya)
    pt2 = prefix_sums([t * t for t in ta])
    pty = prefix_sums([t * y for t, y in zip(ta, ya)])
    py2 = prefix_sums([y * y for y in ya])
    n = m
    flat = linfit_sse(n, pt[n], py[n], pt2[n], pty[n], py2[n])
    if flat is None:
        return None
    best = None
    for j in range(max(4, lo), min(m - 4, hi) + 1):
        tau = ta[j]
        # hinge regressor u = max(0, t - tau); post part is indices >= j
        k = m - j
        su = (pt[n] - pt[j]) - k * tau
        suu = (pt2[n] - pt2[j]) - 2.0 * tau * (pt[n] - pt[j]) + k * tau * tau
        suy = (pty[n] - pty[j]) - tau * (py[n] - py[j])
        # regression of y on [1, u]: need sums over all points
        sx = su
        sxx = suu
        sxy = suy
        sy = py[n]
        syy = py2[n]
        den = n * sxx - sx * sx
        if den <= 1e-12:
            continue
        b = (n * sxy - sx * sy) / den
        if b <= 0:
            continue
        a = (sy - b * sx) / n
        sse = syy - a * sy - b * sxy
        sse = max(sse, 0.0)
        rise = b * (ta[-1] - tau)
        if best is None or sse < best[4]:
            best = (tau, b, rise, sse, sse)
    if best is None:
        return None
    tau, b, rise, sse, _ = best
    if sse <= 1e-12:
        f = 1e9
    else:
        f = ((flat - sse) / 2.0) / (sse / max(m - 3, 1))
    return (tau, b, rise, f, sse)


def rolling_median(ya, w=5):
    half = w // 2
    out = []
    for i in range(len(ya)):
        lo = max(0, i - half)
        hi = min(len(ya), i + half + 1)
        out.append(median(ya[lo:hi]))
    return out


def find_spike(ta, ya, sig):
    """Find a genuine elevated segment that later recovers.

    Elevation and recovery are measured against the LOCAL baseline just
    before the segment (the median of the readings right before it), not
    a global median: a step to a plateau must never read as a spike, and
    a recovery must return to the pre-spike level, not merely drop below
    some global threshold.  Returns (onset_time, peak_dex) or None.
    """
    m = len(ya)
    if m < 15:
        return None
    ref = quantile(ya, 0.25)
    thr = ref + max(SPIKE_MIN_DEX, 3.0 * sig)
    sm = rolling_median(ya, 5)
    # runs of elevated smoothed values, bridging gaps of <= 2 readings
    runs = []
    i = 0
    while i < m:
        if sm[i] > thr:
            j = i
            gap = 0
            last = i
            while j + 1 < m:
                if sm[j + 1] > thr:
                    j += 1
                    last = j
                    gap = 0
                elif gap < 2 and j + 2 < m and sm[j + 2] > thr:
                    gap += 1
                    j += 1
                else:
                    break
            runs.append((i, last))
            i = last + 1
        else:
            i += 1
    # merge runs separated by less than 3 days: one gradual elevation is
    # one event, not several spikes
    merged = []
    for r in runs:
        if merged and ta[r[0]] - ta[merged[-1][1]] < 3.0:
            merged[-1] = (merged[-1][0], r[1])
        else:
            merged.append(r)
    runs = merged
    # Evaluate every run against its own local baseline, then keep only
    # runs that stand alone: recurring operating levels produce several
    # similar elevated runs, a genuine spike produces one.
    cands = []
    for (a, b) in runs:
        if b - a + 1 < 4:
            continue
        if ta[b] - ta[a] < 2.0:
            continue
        pre_vals = ya[max(0, a - 15) : a]
        if len(pre_vals) < 4:
            continue
        pre_base = median(pre_vals)
        peak = max(sm[a : b + 1])
        med_elev = median(sm[a : b + 1]) - pre_base
        if peak - pre_base < max(SPIKE_MIN_PEAK_DEX, 4.0 * sig):
            continue
        if med_elev < max(SPIKE_MIN_DEX, 3.0 * sig):
            continue
        # recovery: the readings after the segment return to the local
        # pre-spike baseline and stay there (a plateau after a step, or
        # a dip to the inactive floor, is not a recovery)
        post_vals = ya[b + 1 : b + 1 + 10]
        if len(post_vals) < 3:
            continue
        rec = median(post_vals[:5])
        if abs(rec - pre_base) > max(0.10, 3.0 * sig):
            continue
        onset = ta[a] if a == 0 else 0.5 * (ta[a - 1] + ta[a])
        cands.append((onset, peak - pre_base))
    # drop any candidate contested by a similar-or-stronger run
    # (recurring levels contest each other; a lone spike does not)
    kept = []
    for (onset, elev) in cands:
        if any(
            o2 != onset and e2 >= 0.7 * elev for (o2, e2) in cands
        ):
            continue
        kept.append((onset, elev))
    kept.sort(key=lambda c: -c[1])
    return kept


# --------------------------------------------------------------------------
# 4. rule C: a short elevated tail only
# --------------------------------------------------------------------------

def rule_c_tail(ta, ya, sig):
    """True when the series ends in a clear upward departure with only
    2-5 elevated active readings, too recent to confirm (rule C).
    The tail must JUMP from the level immediately before it: a genuine
    continuing rise is already elevated before the tail, so its last
    readings do not jump from the level just before them."""
    m = len(ya)
    if m < 20:
        return False
    for tail_len in (2, 3, 4, 5):
        tail = ya[m - tail_len :]
        pre = ya[max(0, m - tail_len - 6) : m - tail_len]
        if len(pre) < 4:
            continue
        base = median(pre)
        if median(tail) - base < max(TAIL_MIN_DEX, 3.0 * sig):
            continue
        if min(tail) - base < max(0.04, 1.5 * sig):
            continue
        # the level just before the tail must itself be flat: if the
        # readings before the tail are already trending up, this is a
        # continuing rise, not a sudden tail departure
        pre2 = ya[max(0, m - tail_len - 12) : max(0, m - tail_len - 6)]
        if len(pre2) >= 4 and abs(median(pre) - median(pre2)) >= 0.08:
            continue
        # not a decaying restart transient: tail must not fall back
        if tail[-1] < tail[0] - max(0.06, 2.0 * sig):
            continue
        # not a return to an earlier high regime
        if median(tail) <= quantile(ya[: m - tail_len], 0.9) + 0.02:
            continue
        mid = 0.5 * (ta[m - tail_len - 1] + ta[m - tail_len])
        if ta[-1] - mid < 7.0:
            return True
    return False



# --------------------------------------------------------------------------
# main classification
# --------------------------------------------------------------------------

def classify(ts, vs):
    n = len(ts)
    if n < 4:
        return ("insufficient_data", None)
    active, _floor = split_floor(ts, vs)
    # active readings (value space), in time order
    idx = [i for i in range(n) if active[i]]
    ta_full = [ts[i] for i in idx]
    va_full = [vs[i] for i in idx]
    if len(idx) < 15:
        return ("insufficient_data", None)
    # A lone high reading amid floor is an inactive-period glitch: it
    # does not count as an active reading.  A reading counts when another
    # active reading lies within a window scaled to the sampling density.
    gaps = [ta_full[i + 1] - ta_full[i] for i in range(len(ta_full) - 1)]
    med_gap = median(gaps) if gaps else 1.0
    window = max(3.0, 3.0 * med_gap)
    keep = []
    for i, t in enumerate(ta_full):
        near = False
        for j in (i - 1, i + 1):
            if 0 <= j < len(ta_full) and abs(ta_full[j] - t) <= window:
                near = True
                break
        if near or len(ta_full) == 1:
            keep.append(i)
    if len(keep) >= 15:
        idx = [idx[i] for i in keep]
        ta_full = [ts[i] for i in idx]
        va_full = [vs[i] for i in idx]
    # rule B: active span under 14 days
    if ta_full[-1] - ta_full[0] < 14.0:
        return ("insufficient_data", None)
    # rule A (again, after glitch filtering)
    if len(ta_full) < 15:
        return ("insufficient_data", None)

    ya_full = [math.log10(v) if v > 0 else -9.0 for v in va_full]
    glitch = find_glitches(ta_full, ya_full)
    ta = [t for t, g in zip(ta_full, glitch) if not g]
    ya = [y for y, g in zip(ya_full, glitch) if not g]
    va = [v for v, g in zip(va_full, glitch) if not g]
    if len(ta) < 15:
        ta, ya, va = ta_full, ya_full, va_full
    sig = noise_sigma(ya, ta)

    # --- spike first: elevation plus recovery ---------------------------
    for onset, _peak in find_spike(ta, ya, sig):
        pre = [t for t in ta if t < onset]
        post = [t for t in ta_full if t >= onset]
        if (
            len(pre) >= 6
            and len(post) >= 7
            and pre[-1] - pre[0] >= 10.0
            and post[-1] - post[0] >= 14.0
        ):
            return ("spike_recovery", round(onset, 4))

    # --- rule C: sudden tail departure, too recent to confirm -----------
    # (checked before step/hinge: a 2-5 reading tail jump can otherwise
    # masquerade as a hinge rise)
    if rule_c_tail(ta, ya, sig):
        return ("insufficient_data", None)

    # --- step and hinge fits --------------------------------------------
    step = best_step(ta, ya, sig)
    hinge = best_hinge(ta, ya)

    step_ok = False
    step_onset = None
    step_delta = 0.0
    if step is not None:
        k, delta, z = step
        if z >= STEP_MIN_Z and delta >= STEP_MIN_DEX:
            pre = ya[:k]
            post = ya[k:]
            # a genuine level shift moves the whole distribution, not
            # just its middle (a changing mix of operating levels does not)
            d25 = quantile(post, 0.25) - quantile(pre, 0.25)
            d75 = quantile(post, 0.75) - quantile(pre, 0.75)
            if d25 >= 0.03 and d75 >= 0.03:
                step_ok = True
                step_delta = delta
                step_onset = 0.5 * (ta[k - 1] + ta[k])

    hinge_ok = False
    hinge_onset = None
    hinge_rise = 0.0
    if hinge is not None:
        tau, _b, rise, f, _sse = hinge
        if f >= HINGE_MIN_F and rise >= HINGE_MIN_RISE_DEX:
            hinge_ok = True
            hinge_onset = tau
            hinge_rise = rise

    if step_ok or hinge_ok:
        # post-onset shape decides rise vs plateau.  Anchor on the step
        # onset when a step fired: a hinge bend placed mid-way through a
        # step makes the post window straddle the step, so a flat plateau
        # looks like a rise.
        tau = step_onset if step_ok else hinge_onset
        post = [(t, y) for t, y in zip(ta, ya) if t >= tau]
        pre = [(t, y) for t, y in zip(ta, ya) if t < tau]
        if len(post) >= 7 and len(pre) >= 6:
            span = post[-1][0] - post[0][0]
            cut = post[0][0] + 0.25 * span
            early = [y for t, y in post if t <= cut] or [post[0][1]]
            late = [y for t, y in post if t >= post[-1][0] - 0.25 * span]
            late = late or [post[-1][1]]
            end_rise = median(late) - median(early)
            pre_med = median([y for _t, y in pre])
            post_med = median([y for _t, y in post])
            if end_rise >= RISE_END_DEX and post_med - pre_med >= STEP_MIN_DEX:
                tau_rise = best_hinge_combined(ta, ya, va)
                if tau_rise is not None:
                    tau = tau_rise
                return ("sustained_rise", round(tau, 4))
            if step_ok or post_med - pre_med >= STEP_MIN_DEX:
                onset = step_onset if step_ok else tau
                return ("step_stable", round(onset, 4))
            if hinge_ok:
                tau_rise = best_hinge_combined(ta, ya, va)
                if tau_rise is not None:
                    tau = tau_rise
                return ("sustained_rise", round(tau, 4))
        elif step_ok:
            return ("step_stable", round(step_onset, 4))
        elif hinge_ok:
            return ("sustained_rise", round(hinge_onset, 4))

    return ("no_change", None)


def process_case(data):
    ts = data.get("timestamps", [])
    vs = data.get("values", [])
    if not isinstance(ts, list) or not isinstance(vs, list):
        return {"label": "insufficient_data", "onset_time": None}
    m = min(len(ts), len(vs))
    ts = [float(x) for x in ts[:m]]
    vs = [float(x) for x in vs[:m]]
    pairs = sorted(zip(ts, vs))
    ts = [p[0] for p in pairs]
    vs = [p[1] for p in pairs]
    try:
        label, onset = classify(ts, vs)
    except Exception:
        label, onset = "insufficient_data", None
    if label not in CHANGES:
        onset = None
    else:
        if onset is None or not (ts[0] - 1e-9 <= onset <= ts[-1] + 1e-9):
            onset = 0.5 * (ts[0] + ts[-1])
        onset = min(max(onset, ts[0]), ts[-1])
        onset = round(float(onset), 4)
    return {"label": label, "onset_time": onset}


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return 0
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[: -len(".in")]
        in_path = os.path.join(in_dir, name)
        out_path = os.path.join(out_dir, stem + ".out")
        try:
            with open(in_path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            result = process_case(data)
        except Exception:
            result = {"label": "insufficient_data", "onset_time": None}
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(result) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
