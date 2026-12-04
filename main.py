#!/usr/bin/env python3
"""Breakout Radar: rank the eligible Roblox games most likely to pass
100,000 total visits within 30 days of a snapshot.

Method: logistic regression over 24 features per game (snapshot fields +
14 daily visit counts), fitted offline on the 12 public practice
snapshots (L2 lam=1.0).  A snapshot-level platform-drift gate returns an
empty list for dead weeks; the list length adapts to the expected number
of breakouts (quiet 3 / normal 6 / viral 10).

Pure standard library, deterministic: ties break by game id.
Reads /input/<id>.in (or $MAKEFUN_INPUT_DIR), writes /output/<id>.out
(or $MAKEFUN_OUTPUT_DIR) as a bare JSON list of at most 10 ids.
"""

import json
import math
import os

# --- fitted logistic-regression weights (lam=1.0, 12 practice snapshots) ---
BIAS = -6.236561
W = [
    0.038753, 0.363220, 0.513410, -0.574684, 0.420209, 0.505193,
    0.277810, -0.360654, -0.336793, 0.267349, -0.260363, -1.342060,
    -0.444512, 0.941245, -0.392634, 1.354134, -0.094098, 0.398335,
    0.428765, 1.087359, -0.550043, 0.543157, 0.537802, 0.143917,
]
MU = [
    -2.067199, 0.052467, 2.459892, 3.572775, 4.727516, 4.712229,
    1.110747, 0.123526, 0.089672, 0.812668, 0.205903, 0.648472,
    0.661428, 0.409529, 3.364013, 0.245448, 7.052963, 0.852258,
    0.142685, 5.596099, 0.095484, 0.588537, 0.273050, 0.342047,
]
SD = [
    1.316321, 0.029847, 0.620091, 1.581743, 1.571009, 1.546112,
    1.821580, 0.204319, 0.537556, 1.417106, 0.183199, 0.798512,
    0.201841, 0.173186, 1.621902, 0.304636, 1.471542, 0.287697,
    0.178759, 3.626753, 0.293882, 0.186199, 0.234008, 0.694287,
]

THRESHOLD = 0.15      # minimum breakout probability to list a game
DRIFT_GATE = 0.08     # log platform drift below this -> dead week -> []
EXPECT_NORMAL = 3.5   # expected breakouts at/above this -> up to 6 picks
EXPECT_VIRAL = 6.0    # expected breakouts at/above this -> up to 10 picks


def _slope(xs):
    """Least-squares slope of a short series against its day index."""
    m = len(xs)
    if m < 2:
        return 0.0
    mid = (m - 1) / 2.0
    mean = sum(xs) / m
    num = sum((i - mid) * (xs[i] - mean) for i in range(m))
    den = sum((i - mid) ** 2 for i in range(m))
    return num / den if den else 0.0


def platform_drift(games):
    """Log ratio of the platform's mean daily visits, last 3 vs first 3 days."""
    if not games:
        return 0.0
    n = len(games[0].get("daily_visits") or [0])
    if n == 0:
        return 0.0
    totals = [0.0] * n
    for g in games:
        dv = g.get("daily_visits") or []
        for d in range(min(n, len(dv))):
            totals[d] += float(dv[d])
    k = min(3, n)
    first = sum(totals[:k]) / k
    last = sum(totals[-k:]) / k
    return math.log((last + 1.0) / (first + 1.0))


def features(g, drift):
    """24 features: 8 snapshot fields + 14 daily counts, in fixed order."""
    dv = [float(x) for x in (g.get("daily_visits") or [])]
    n = len(dv)
    visits = float(g.get("visits") or 0)
    fav = float(g.get("favorites") or 0)
    sess = float(g.get("avg_session_min") or 0)
    days = float(g.get("days_since_release") or 1)
    s = sum(dv)
    last = dv[-1] if n else 0.0
    k = min(3, n) if n else 1
    last3 = sum(dv[-k:]) / k if n else 0.0
    first3 = sum(dv[:k]) / k if n else 0.0
    half = n // 2
    first_half = sum(dv[:half]) / half if half else 0.0
    second_half = sum(dv[half:]) / (n - half) if n - half else 0.0
    lx = [math.log(x + 1.0) for x in dv]
    slope = _slope(lx)
    accel = _slope(lx[half:]) - _slope(lx[:half])
    max_dv = max(dv) if n else 0.0
    nz = [x for x in dv if x > 0]
    med_nz = sorted(nz)[len(nz) // 2] if nz else 0.0
    mean = s / n if n else 0.0
    var = sum((x - mean) ** 2 for x in dv) / n if n else 0.0
    cv = math.sqrt(var) / mean if mean > 0 else 0.0
    up = (sum(1 for i in range(1, n) if dv[i] > dv[i - 1]) / (n - 1)
          if n > 1 else 0.0)
    active = sum(1 for x in dv if x > 0)
    fav_ratio = fav / visits if visits > 0 else 0.0
    need = (100000.0 - visits) / max(30.0 * last3, 1.0)
    growth = math.log((last3 + 5.0) / (first3 + 5.0))
    return [
        math.log(max(visits, 1.0) / 25000.0),
        fav_ratio,
        math.log(max(sess, 0.1)),
        math.log(max(days, 1.0)),
        math.log1p(last),
        math.log1p(last3),
        growth,
        slope,
        accel,
        math.log((second_half + 5.0) / (first_half + 5.0)),
        max_dv / s if s > 0 else 0.0,
        math.log(max(max_dv, 1.0) / max(med_nz, 1.0)),
        1.0 / (1.0 + cv),
        up,
        math.log(need) if need > 0 else 0.0,
        3.0 * last3 / visits if visits > 0 else 0.0,
        math.log1p(s),
        active / n if n else 0.0,
        last / s if s > 0 else 0.0,
        math.log1p(max(visits - s, 0.0)),
        1.0 if days <= 3 else 0.0,
        math.log1p(last) / max(math.log1p(visits), 1e-9),
        drift,
        drift * growth,
    ]


def breakout_prob(feats):
    z = BIAS
    for wi, mu, sd, xi in zip(W, MU, SD, feats):
        z += wi * (xi - mu) / sd
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def rank_snapshot(snapshot):
    games = snapshot.get("games") or []
    drift = platform_drift(games)
    if drift < DRIFT_GATE:
        return []
    scored = []
    expected = 0.0
    for g in games:
        try:
            visits = float(g.get("visits") or 0)
        except (TypeError, ValueError):
            continue
        if visits >= 25000:
            continue
        gid = g.get("id")
        if not isinstance(gid, str):
            continue
        p = breakout_prob(features(g, drift))
        expected += p
        scored.append((p, gid))
    if not scored:
        return []
    if expected >= EXPECT_VIRAL:
        limit = 10
    elif expected >= EXPECT_NORMAL:
        limit = 6
    else:
        limit = 3
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [gid for p, gid in scored if p >= THRESHOLD][:limit]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    try:
        os.makedirs(out_dir, exist_ok=True)
    except OSError:
        pass
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return
    # Clear stale outputs (files only; never remove the directory itself).
    try:
        for name in os.listdir(out_dir):
            path = os.path.join(out_dir, name)
            try:
                if os.path.isfile(path):
                    os.remove(path)
            except OSError:
                pass
    except OSError:
        pass
    for name in names:
        if not name.endswith(".in"):
            continue
        in_path = os.path.join(in_dir, name)
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        picks = []
        try:
            with open(in_path, "r", encoding="utf-8") as fh:
                snapshot = json.load(fh)
            picks = rank_snapshot(snapshot)
        except Exception:
            picks = []
        try:
            with open(out_path, "w", encoding="utf-8") as fh:
                json.dump(picks, fh)
                fh.write("\n")
        except OSError:
            pass


if __name__ == "__main__":
    main()
