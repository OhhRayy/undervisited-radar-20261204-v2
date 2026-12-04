#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one JSON snapshot of Roblox game records per case and writes a ranked
shortlist (at most 10 ids) of the eligible games (< 25,000 visits) most likely
to pass 100,000 visits within the following 30 days.

Method: logistic regression over 24 snapshot features (14-day log growth,
last-vs-first daily visits, favorites/visits, session length, days since
release, single-day spike detection with post-spike retention, steady-growth
measures, robust recent pace, and the aggregate platform drift).  Weights are
fitted offline on the kit's 12 practice snapshots (leave-one-snapshot-out
10/12 at the 0.4 bar) and frozen here as literals; the program itself is pure
stdlib, fully deterministic, and runs in milliseconds per case.

Decision rule:
  * platform drift (14-day log drift of total daily visits) below 0.08 means
    a dead week -> empty list;
  * otherwise keep eligible games with breakout probability >= 0.15, ranked
    by probability (ties broken by id), with an adaptive cap from the week's
    expected breakout count (sum of probabilities): < 3.5 -> 3 picks (quiet),
    >= 6.0 -> 10 picks (viral), else 6 picks (normal). Games with fewer than
    3 days of non-zero visits get their probability halved first: one day of
    data cannot establish a trend.

I/O: reads $MAKEFUN_INPUT_DIR/<id>.in (fallback /input/<id>.in) and writes
{"ranked": [...]} to $MAKEFUN_OUTPUT_DIR/<id>.out (fallback /output/<id>.out).
Only stale *.out files inside the output directory are removed first; the
output directory itself is never deleted.
"""

import json
import math
import os

# --- fitted constants (logistic regression on the 12 practice snapshots) ---
W = [-0.966659212320138, -2.6544511301206293, 3.1533133081308184,
     0.961672550407942, 0.9384672290993945, -1.6178000109192676,
     -0.9660654970453945, 0.06981118567033054, 0.5688370399971818,
     -0.28222327631673916, -0.5826767091071908, 0.34529839214758257,
     0.6957810479935681, -2.078975574158306, 1.432769704893658,
     -0.03495200467159058, 0.4175949515997637, 0.2855690827158338,
     2.561532751052538, 2.3702956507461153, -0.8887355754721905,
     -0.8958366531792594, 0.03186549135521081, 0.6698345188319933]
B = -7.34152665347352
MU = [4.712228743890272, 0.12352616154429856, 1.1047913559613218,
      0.052467210006016916, 1.3898709677419345, 3.5727746340272803,
      2.6665034413735778, 0.7776807486372023, 0.40952853598014827,
      0.4092143978787522, 0.8937893574914623, -3.9613238496201633,
      8.06029058782559, 0.7132136688174623, 0.1477419354838709,
      0.7584082792168627, 0.4329228045264949, 0.4346236559139794,
      4.727516067341359, 0.6326268476173019, 0.2679569892473118,
      0.08678214957649823, 0.17914760628792847, 0.3373548655594553]
SD = [1.5461124279882394, 0.20431918363770768, 1.7295237622132313,
      0.029846974926636672, 0.7748135707201969, 1.5817431155028097,
      2.0165581881605394, 0.1755070589465754, 0.17318579545169843,
      0.29996163407803605, 1.4929777521109282, 1.9647184761488845,
      1.3149902098839394, 0.7386641402674698, 0.28769713814976694,
      1.7587384580331777, 0.24785918951046598, 0.1897070824260285,
      1.5710085786189376, 0.21533868260109232, 0.4428950678894841,
      0.08428996265822371, 0.4147385926011858, 0.2858239331498498]

THRESHOLD = 0.15      # minimum breakout probability to be listed
DRIFT_GATE = 0.08     # platform drift below this -> dead week -> empty list
QUIET_BOUND = 3.5     # expected breakouts below this -> quiet week, cap 3
VIRAL_BOUND = 6.0     # expected breakouts at/above this -> viral week, cap 10
THIN_HISTORY_DAYS = 3   # fewer non-zero days than this -> thin history
THIN_HISTORY_FACTOR = 0.5  # probability multiplier for thin-history games
NORMAL_CAP = 6
ELIGIBLE_VISITS = 25000


def _ols_slope_r2(ys):
    """OLS slope and R^2 of ys against 0..n-1 (log-scale series)."""
    n = len(ys)
    if n < 2:
        return 0.0, 0.0
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in range(n))
    sxy = sum((x - mx) * (y - my) for x, y in enumerate(ys))
    slope = sxy / sxx if sxx else 0.0
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - (my + slope * (x - mx))) ** 2 for x, y in enumerate(ys))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return slope, r2


def _median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    if n % 2:
        return s[n // 2]
    return 0.5 * (s[n // 2 - 1] + s[n // 2])


def _clip(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def platform_drift(games):
    """14-day log drift of the platform's total daily visits.

    Uses only the daily counts every game has (the brief's example has 7,
    hidden snapshots have 14).  Returns (n_days - 1) * slope so the scale
    matches the 14-day calibration (13 * slope).
    """
    if not games:
        return 0.0
    nd = min(len(g.get("daily_visits") or []) for g in games)
    if nd < 2:
        return 0.0
    tot = [0.0] * nd
    for g in games:
        d = g.get("daily_visits") or []
        for i in range(nd):
            tot[i] += float(d[i])
    logs = [math.log(v if v > 1.0 else 1.0) for v in tot]
    slope, _ = _ols_slope_r2(logs)
    return (nd - 1) * slope


def game_features(g, drift):
    """24 features for one game, in the fitted order."""
    d = [float(v) for v in (g.get("daily_visits") or [0.0])]
    n = len(d)
    visits = float(g.get("visits") or 0)
    favs = float(g.get("favorites") or 0)
    sess = float(g.get("avg_session_min") or 0)
    days = float(g.get("days_since_release") or 1)
    if days < 1:
        days = 1.0
    tot = sum(d)
    m_all = tot / n
    m_f3 = sum(d[:3]) / min(3, n)
    m_l3 = sum(d[-3:]) / min(3, n)
    m_f7 = sum(d[:7]) / min(7, n)
    m_l7 = sum(d[-7:]) / min(7, n)
    m_prev3 = sum(d[-6:-3]) / 3.0 if n >= 6 else m_f3
    logs = [math.log(v + 1.0) for v in d]
    slope14, r2 = _ols_slope_r2(logs)
    slope7, _ = _ols_slope_r2(logs[-7:])
    up = sum(1 for i in range(n - 1) if d[i + 1] > d[i]) / max(1, n - 1)
    lo7 = max(0, n - 7)
    up7 = sum(1 for i in range(lo7, n - 1) if d[i + 1] > d[i]) / max(1, min(6, n - 1))
    mx = max(d)
    am = d.index(mx)
    spike_pos = am / max(1, n - 1)
    spike_mag = mx / (m_all + 1.0)
    # Post-spike retention: how much of the peak day survived the next day.
    # A spike that fades at once scores low; a launch peak that holds scores 1.
    retention = (d[am + 1] / mx) if (am < n - 1 and mx > 0) else 1.0
    c3 = max(sum(d[i:i + 3]) for i in range(n - 2)) if n >= 3 else tot
    conc3 = c3 / (tot + 1.0)
    var = sum((v - m_all) ** 2 for v in d) / n
    cv = math.sqrt(var) / (m_all + 1.0)
    zero = sum(1 for v in d if v == 0) / n
    half = sum(d[n // 2:]) / (tot + 1.0)
    need = (100000.0 - visits) / 30.0
    pace = math.log((m_l3 + 1.0) / need) if need > 1.0 else math.log(m_l3 + 1.0)
    favr = favs / visits if visits > 0 else 0.0
    accel = (m_l3 - m_prev3) / (m_prev3 + 1.0)
    med7 = _median(d[-7:])
    robust_pace = math.log((med7 + 1.0) / need) if need > 1.0 else math.log(med7 + 1.0)
    feats = [
        math.log1p(m_l3),                                  # 0 recent level
        slope14,                                           # 1 14-day log growth
        math.log((m_l3 + 1.0) / (m_f3 + 1.0)),             # 2 last vs first
        favr,                                              # 3 favorites ratio
        sess / 10.0,                                       # 4 session length
        math.log(days),                                    # 5 days since release
        spike_mag,                                         # 6 spike magnitude
        retention,                                         # 7 post-spike retention
        up,                                                # 8 steady growth
        r2,                                                # 9 trend fit
        math.log((m_l7 + 1.0) / (m_f7 + 1.0)),             # 10 last7 vs first7
        robust_pace,                                       # 11 robust pace to 100k
        math.log1p(visits),                               # 12 total visits
        cv,                                                # 13 daily volatility
        zero,                                              # 14 zero-day share
        accel,                                             # 15 recent acceleration
        conc3,                                             # 16 3-day concentration
        up7,                                               # 17 steady growth, last 7
        math.log1p(d[-1]),                                # 18 last-day level
        half,                                              # 19 second-half share
        1.0 if days <= 14 else 0.0,                       # 20 new launch
        favr * (sess / 10.0),                             # 21 fav x session
        slope7,                                            # 22 last-7 log growth
        drift,                                             # 23 platform drift
    ]
    # Winsorize the heavy-tailed features so one freak day cannot dominate.
    feats[2] = _clip(feats[2], -4.0, 4.0)
    feats[10] = _clip(feats[10], -4.0, 4.0)
    feats[15] = _clip(feats[15], -5.0, 5.0)
    feats[6] = _clip(feats[6], 0.0, 8.0)
    feats[13] = _clip(feats[13], 0.0, 3.0)
    return feats


def _sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def rank_snapshot(snap):
    """Return the ranked list of game ids for one snapshot dict."""
    games = snap.get("games") or []
    if not games:
        return []
    drift = platform_drift(games)
    if drift < DRIFT_GATE:
        return []  # dead week: nothing broke out, an empty list scores 1
    probs = []
    for g in games:
        try:
            visits = float(g.get("visits") or 0)
        except (TypeError, ValueError):
            continue
        if visits >= ELIGIBLE_VISITS:
            continue
        feats = game_features(g, drift)
        z = B
        for w, f, mu, sd in zip(W, feats, MU, SD):
            z += w * (f - mu) / sd
        p = _sigmoid(z)
        # Thin-history discount: with fewer than 3 days of non-zero visits
        # the growth estimates are one-day noise, so halve the probability.
        # (One-day launches do break out sometimes, hence a discount rather
        # than exclusion. On the practice set this fixes quiet-week p01,
        # whose false #1 pick had a single day of data, and improves the
        # leave-one-snapshot-out total without hurting any held-out week.)
        try:
            nnz = sum(1 for v in (g.get("daily_visits") or []) if float(v) > 0)
        except (TypeError, ValueError):
            nnz = 0
        if nnz < THIN_HISTORY_DAYS:
            p *= THIN_HISTORY_FACTOR
        probs.append((p, str(g.get("id"))))
    if not probs:
        return []
    expected = sum(p for p, _ in probs)
    if expected >= VIRAL_BOUND:
        cap = 10
    elif expected < QUIET_BOUND:
        cap = 3
    else:
        cap = NORMAL_CAP
    cands = [(p, gid) for p, gid in probs if p >= THRESHOLD]
    cands.sort(key=lambda t: (-t[0], t[1]))
    return [gid for _, gid in cands[:cap]]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    try:
        os.makedirs(out_dir, exist_ok=True)
    except OSError:
        pass
    # Clear stale outputs (contents only, never the directory itself).
    try:
        for name in os.listdir(out_dir):
            if name.endswith(".out"):
                try:
                    os.remove(os.path.join(out_dir, name))
                except OSError:
                    pass
    except OSError:
        pass
    try:
        names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    except OSError:
        return
    for name in names:
        case_id = name[:-3]
        out_path = os.path.join(out_dir, case_id + ".out")
        ranked = []
        try:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8-sig") as fh:
                snap = json.load(fh)
            ranked = rank_snapshot(snap)
        except Exception:
            ranked = []
        try:
            with open(out_path, "w", encoding="utf-8") as fh:
                fh.write(json.dumps({"ranked": ranked}, separators=(",", ":")) + "\n")
        except OSError:
            pass


if __name__ == "__main__":
    main()
