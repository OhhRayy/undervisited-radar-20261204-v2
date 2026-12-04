#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) from the single
*.in file in $MAKEFUN_INPUT_DIR (fallback /input) and writes
{"ranked": [...]} to $MAKEFUN_OUTPUT_DIR/<id>.out (fallback /output/<id>.out).

Method: 24-feature logistic regression (L2 lam=0.2, fitted on the 12 public
practice snapshots) over each eligible game (visits < 25000). The features
capture log growth, level, favorites/session quality, spike shape and
post-spike retention, steady-growth consistency, robust recent pace and the
aggregate platform drift of the snapshot week. Heavy-tailed features are
winsorized. Games with fewer than 3 nonzero days get their probability
halved before the threshold, because a one-day launch is not evidence yet.
Picks need probability >= 0.15; the list length adapts to how many games
clear the bar (3 in a quiet week, 6 normally, 10 in a viral week). When the
whole platform drifts down (aggregate drift < 0.07, the midpoint between
the dead weeks' drift of at most +0.059 and the weakest breakout week's
+0.084 on the practice snapshots) the week is a dead week and the answer
is the empty list.

Pure standard library, fully deterministic, no network, no randomness.
"""

import json
import math
import os
import sys

INTERCEPT = -6.377286
MU = [0.960069, 0.171964, 0.282157, 0.262336, 1.273277, 1.188636, 1.195781,
      0.530184, 0.455682, 0.409214, 0.749134, 1.156206, 0.179968, 0.755272,
      0.852258, 0.153022, 0.925239, 0.852258, 1.611619, 0.993791, 0.3902,
      0.142304, 0.571682, 0.198322]
SD = [1.440104, 0.913558, 0.79167, 0.149235, 0.564623, 0.523608, 0.480598,
      0.300628, 0.193915, 0.299962, 1.207799, 0.37556, 0.814089, 1.215981,
      0.287697, 0.844753, 0.057423, 0.287697, 0.262335, 0.282902, 0.336585,
      0.178069, 1.365325, 0.16247]
W = [0.226106, 1.635914, 0.235837, 0.048026, 0.58596, -1.3554, -1.237532,
     0.052331, 0.161545, 0.270308, -0.435487, 0.336015, -1.210639, -0.547739,
     -0.411972, 0.57546, 0.965277, -0.411972, -0.003719, 0.897036, -0.075485,
     1.679575, 0.343943, 0.554568]

THRESHOLD = 0.15
# Drift gate: placed at the midpoint of the observed gap, not at its edge.
# On the 12 practice snapshots the dead weeks drift at most +0.059 while
# the weakest breakout week drifts +0.084, so the gate sits at 0.07, the
# max-margin point between the two groups; a gate at the gap's upper edge
# would wrongly empty a hidden quiet week that drifts only slightly lower.
DRIFT_GATE = 0.07
THIN_DISCOUNT = 0.5
ELIGIBLE_VISITS = 25000


def clamp(x, lo, hi):
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


def _slope_r2(xs, ys):
    n = len(xs)
    if n < 2:
        return 0.0, 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    syy = sum((y - my) ** 2 for y in ys)
    if sxx <= 0:
        return 0.0, 0.0
    b = sxy / sxx
    r2 = (sxy * sxy / (sxx * syy)) if syy > 0 else 0.0
    return b, clamp(r2, 0.0, 1.0)


def platform_drift(games):
    """Aggregate log ratio of second-half to first-half daily visits,
    summed over every game in the snapshot (established games included).
    Positive in viral weeks, near zero in normal weeks, negative in dead
    weeks; the gate below separates weeks where nothing breaks out."""
    first = 0.0
    second = 0.0
    for g in games:
        d = g.get("daily_visits") or []
        if not d:
            continue
        k = len(d) // 2
        first += sum(d[:k])
        second += sum(d[k:])
    return math.log((second + 1.0) / (first + 1.0))


def features(g, drift):
    d = [float(v) for v in (g.get("daily_visits") or [])]
    n = len(d) or 1
    if not d:
        d = [0.0]
        n = 1
    nz_idx = [i for i, v in enumerate(d) if v > 0]
    nz = len(nz_idx)
    first_nz = nz_idx[0] if nz_idx else n - 1
    last = d[-1]
    first = d[first_nz]
    total = sum(d)
    mean = total / n
    lg = [math.log1p(v) for v in d]
    slope, r2 = _slope_r2(list(range(n)), lg)
    k = n // 2
    second_lg = lg[k:]
    slope2, _ = _slope_r2(list(range(len(second_lg))), second_lg)
    up = 0
    tot = 0
    for i in range(n - 1):
        if d[i] > 0:
            tot += 1
            if d[i + 1] > d[i]:
                up += 1
    upfrac = up / tot if tot else 0.0
    mx = max(d)
    spike = mx / (mean + 1.0)
    sp_idx = d.index(mx)
    post = d[sp_idx + 1:]
    ret = (sum(post) / len(post) / mx) if post and mx > 0 else 0.0
    rec = (n - 1 - sp_idx) / n
    h1 = sum(d[:k])
    h2 = sum(d[k:])
    half = math.log((h2 + 1.0) / (h1 + 1.0))
    mean_a = sum(d[:k]) / k if k else 0.0
    mean_b = sum(d[k:]) / (n - k) if n - k else 0.0
    pace = math.log((mean_b + 1.0) / (mean_a + 1.0))
    last3 = sum(d[-3:]) / 3.0
    first3nz = (sum(d[i] for i in nz_idx[:3]) / len(nz_idx[:3])) if nz_idx else 0.0
    rec3 = math.log((last3 + 1.0) / (first3nz + 1.0))
    seg = d[max(0, n - 7):n - 1]
    prev = sum(seg) / len(seg) if seg else mean
    last_vs_prev = math.log((last + 1.0) / (prev + 1.0))
    lg_nz = [lg[i] for i in nz_idx] if nz_idx else [0.0]
    ml = sum(lg_nz) / len(lg_nz)
    var = sum((v - ml) ** 2 for v in lg_nz) / len(lg_nz)
    cv = math.sqrt(var) / (abs(ml) + 1e-9)
    visits = g.get("visits", 0)
    favs = g.get("favorites", 0)
    fav = favs / visits if visits > 0 else 0.0
    return [
        clamp(slope * 14.0, -3.0, 3.0),
        clamp(math.log((last + 1.0) / (first + 1.0)), -3.0, 3.0),
        clamp(math.log((last + 1.0) / (mean + 1.0)), -3.0, 3.0),
        clamp(fav * 5.0, 0.0, 2.0),
        clamp(g.get("avg_session_min", 0.0) / 10.0, 0.0, 2.0),
        clamp(math.log(max(g.get("days_since_release", 1), 1)) / 3.0, 0.0, 2.0),
        clamp(math.log(spike + 1.0), 0.0, 3.0),
        clamp(ret, 0.0, 1.0),
        upfrac,
        r2,
        clamp(pace, -3.0, 3.0),
        clamp(math.log(mean_b + 1.0) / 4.0, 0.0, 2.0),
        clamp(last_vs_prev, -3.0, 3.0),
        clamp(half, -3.0, 3.0),
        nz / 14.0,
        clamp(rec3, -3.0, 3.0),
        clamp(1.0 - cv, -1.0, 1.0),
        (n - first_nz) / 14.0,
        clamp(math.log(visits + 1.0) / 5.0, 0.0, 2.0),
        clamp(math.log(favs + 1.0) / 5.0, 0.0, 2.0),
        rec,
        clamp(last / (total + 1.0), 0.0, 1.0),
        clamp(slope2 * 7.0, -3.0, 3.0),
        drift,
    ]


def probability(g, drift):
    f = features(g, drift)
    z = INTERCEPT
    for i in range(len(W)):
        z += W[i] * (f[i] - MU[i]) / SD[i]
    if z >= 0:
        p = 1.0 / (1.0 + math.exp(-z)) if z < 700 else 1.0
    else:
        ez = math.exp(z) if z > -700 else 0.0
        p = ez / (1.0 + ez)
    nz = sum(1 for v in (g.get("daily_visits") or []) if v > 0)
    if nz < 3:
        p *= THIN_DISCOUNT
    return p


def rank(snapshot):
    games = snapshot.get("games") or []
    drift = platform_drift(games)
    if drift < DRIFT_GATE:
        return []
    scored = []
    for g in games:
        if g.get("visits", 0) >= ELIGIBLE_VISITS:
            continue
        p = probability(g, drift)
        if p >= THRESHOLD:
            scored.append((-p, str(g.get("id")), p))
    scored.sort()
    cnt = len(scored)
    if cnt < 3.5:
        cap = 3
    elif cnt >= 6.0:
        cap = 10
    else:
        cap = 6
    return [gid for _, gid, _ in scored[:cap]]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    case_id = None
    in_path = None
    if len(sys.argv) > 1 and sys.argv[1].endswith(".in"):
        in_path = sys.argv[1]
        case_id = os.path.basename(in_path)[:-3]
    else:
        try:
            names = sorted(os.listdir(in_dir))
        except OSError:
            names = []
        for name in names:
            if name.endswith(".in"):
                case_id = name[:-3]
                in_path = os.path.join(in_dir, name)
                break
    if in_path is None:
        return 1
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    picks = rank(snapshot)
    # Clear stale outputs from this directory only; never remove the
    # directory itself, and tolerate any failure to clean.
    try:
        for name in os.listdir(out_dir):
            if name.endswith(".out"):
                try:
                    os.remove(os.path.join(out_dir, name))
                except OSError:
                    pass
    except OSError:
        pass
    out_path = os.path.join(out_dir, case_id + ".out")
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": picks}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
