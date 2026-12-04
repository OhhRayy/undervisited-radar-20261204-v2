"""Undervisited Radar: rank the Roblox games most likely to pass 100k visits.

Reads one snapshot (MAKEFUN_INPUT_DIR/<id>.in, default /input) and writes a
ranked shortlist (MAKEFUN_OUTPUT_DIR/<id>.out, default /output).

Model: logistic regression over 24 features built from each game's eight
snapshot fields. A platform-drift gate spots dead weeks (empty list) and the
expected breakout count sets an adaptive list length: viral 10, normal 6,
quiet 3. Only games with a modelled probability of at least 0.08 are listed.
Pure standard library, deterministic, no network.
"""

import json
import math
import os

THRESHOLD = 0.08
ELIGIBLE_MAX_VISITS = 25000
TARGET_VISITS = 100000
FORECAST_DAYS = 30

# Fitted on the 12 public practice snapshots (logistic regression, L2).
# MEANS/STDS standardise the 24 features; WEIGHTS/BIAS score them.
MEANS = [8.060291, 0.052467, 13.898710, 3.651685, 4.727516, 4.445359, 1.475452, 0.151565, 1.081104, 0.205903, 1.610647, 0.721317, 0.080132, 3.333877, 11.276629, 0.105024, 0.409529, 29.816544, 0.282157, 0.867821, 2.973086, 0.601462, 2.466810, 0.632627]
STDS = [1.314990, 0.029847, 7.748136, 1.480906, 1.571009, 1.429476, 2.421922, 0.430685, 1.931331, 0.183199, 2.095783, 0.765757, 0.132111, 1.578948, 0.823869, 0.181852, 0.173186, 170.965778, 0.791670, 0.842900, 4.941214, 1.713925, 0.510765, 0.215339]
WEIGHTS = [1.454394, 0.865811, 0.823777, -0.095238, -0.039290, 0.049555, -0.431534, 0.253092, -0.774349, -0.427145, -0.007528, -2.664208, 2.474385, -1.399810, 1.634831, 2.047068, 0.825633, -0.003526, -0.167448, -0.759332, -0.071587, -0.199715, -0.680070, 1.458189]
BIAS = -6.635247


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    if n % 2:
        return s[n // 2]
    return 0.5 * (s[n // 2 - 1] + s[n // 2])


def _slope(xs):
    """Least-squares slope of xs against 0..n-1, 0.0 for n < 2."""
    n = len(xs)
    if n < 2:
        return 0.0
    mx = (n - 1) / 2.0
    my = _mean(xs)
    num = sum((i - mx) * (x - my) for i, x in enumerate(xs))
    den = sum((i - mx) ** 2 for i in range(n))
    return num / den if den else 0.0


def features(game):
    """24 features from one game's snapshot record."""
    d = [float(x) for x in game.get("daily_visits") or [0.0]]
    n = len(d)
    visits = float(game.get("visits") or 0)
    fav = float(game.get("favorites") or 0)
    sess = float(game.get("avg_session_min") or 0.0)
    age = float(game.get("days_since_release") or 1)

    mean = _mean(d)
    med = _median(d)
    last = d[-1]
    last3 = _mean(d[-3:])
    first3 = _mean(d[:3])
    half = max(1, n // 2)
    first_half = _mean(d[:half])
    last_half = _mean(d[half:])
    prev3 = _mean(d[-6:-3]) if n >= 6 else first3
    total = sum(d)
    var = _mean([(x - mean) ** 2 for x in d])
    std = math.sqrt(var)
    run = 0
    for x in reversed(d):
        if x > 0:
            run += 1
        else:
            break

    slope = _slope(d)
    slope_first = _slope(d[:half])
    slope_second = _slope(d[half:])

    fav_rate = fav / visits if visits > 0 else 0.0
    growth = math.log((last3 + 1.0) / (first3 + 1.0))
    half_growth = math.log((last_half + 1.0) / (first_half + 1.0))
    need = (TARGET_VISITS - visits) / FORECAST_DAYS
    proj_gap = max(0.0, TARGET_VISITS - visits - last3 * FORECAST_DAYS)

    return [
        math.log1p(visits),                                    # 0
        fav_rate,                                               # 1
        sess,                                                   # 2
        math.log1p(age),                                        # 3
        math.log1p(last),                                       # 4
        math.log1p(mean),                                       # 5
        growth,                                                 # 6
        (slope_second - slope_first) / (mean + 1.0),            # 7 accel
        half_growth,                                            # 8
        max(d) / (total + 1e-9),                                # 9 max share
        math.log((max(d) + 1.0) / (med + 1.0)),                 # 10 spike
        std / (mean + 1.0),                                     # 11 cv
        slope / (mean + 1.0),                                   # 12 slope norm
        math.log((need + 1.0) / (last3 + 1.0)),                 # 13 need ratio
        math.log1p(proj_gap),                                   # 14 proj gap
        last / visits if visits > 0 else 0.0,                   # 15 last share
        sum(1 for i in range(1, n) if d[i] > d[i - 1]) / max(n - 1, 1),  # 16 mono
        (d[-1] - d[-3]) / (d[-3] + 1.0) if n >= 3 else 0.0,     # 17 last3 slope
        math.log((last + 1.0) / (mean + 1.0)),                  # 18 log last/mean
        fav_rate * sess,                                        # 19 fav x session
        math.log1p(age) * growth,                               # 20 age x growth
        math.log((last3 + 1.0) / (prev3 + 1.0)),                # 21 momentum
        math.log1p(run),                                        # 22 trailing nonzero days
        sum(d[-7:]) / (total + 1.0),                            # 23 last-week share
    ]


def probability(game):
    f = features(game)
    z = BIAS
    for w, m, s, x in zip(WEIGHTS, MEANS, STDS, f):
        z += w * ((x - m) / s if s else 0.0)
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def _drift_ratio(games, only_established):
    """Last-3-days over first-3-days platform totals (all or established)."""
    first = 0.0
    last = 0.0
    for g in games:
        if only_established and (g.get("visits") or 0) < ELIGIBLE_MAX_VISITS:
            continue
        d = g.get("daily_visits") or []
        if len(d) < 6:
            continue
        first += sum(d[:3])
        last += sum(d[-3:])
    if first <= 0:
        return 1.0
    return last / first


def rank(snapshot):
    games = snapshot.get("games") or []
    eligible = [g for g in games if (g.get("visits") or 0) < ELIGIBLE_MAX_VISITS]
    if not eligible:
        return []

    # Platform-drift gate: a dead week is flat platform-wide while every
    # live week drifts up. Established games carry the cleanest signal.
    ratio_all = _drift_ratio(games, False)
    ratio_est = _drift_ratio(games, True)
    if ratio_all < 1.09 and ratio_est < 1.0:
        return []

    scored = []
    for g in eligible:
        p = probability(g)
        scored.append((p, g["id"]))
    scored.sort(key=lambda t: (-t[0], t[1]))

    # Adaptive list: the expected breakout count (sum of probabilities)
    # sets the week kind and the cap. Viral 10, normal 6, quiet 3.
    expected = sum(p for p, _ in scored)
    if expected >= 7.5:
        cap = 10
    elif expected >= 3.5:
        cap = 6
    else:
        cap = 3

    return [gid for p, gid in scored if p >= THRESHOLD][:cap]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    except OSError:
        return
    for name in names:
        try:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
                snapshot = json.load(fh)
        except (OSError, ValueError):
            continue
        try:
            picks = rank(snapshot)
        except Exception:
            picks = []
        out_name = name[:-3] + ".out"
        try:
            os.makedirs(out_dir, exist_ok=True)
            with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as fh:
                fh.write(json.dumps(picks))
        except OSError:
            continue


if __name__ == "__main__":
    main()
