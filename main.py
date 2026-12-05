"""Roblox breakout radar for make.fun's "Undervisited Radar" bounty.

Reads one snapshot (MAKEFUN_INPUT_DIR/<id>.in) and writes a ranked shortlist
of eligible games (visits < 25000) most likely to pass 100,000 visits within
the 30 days after the snapshot (MAKEFUN_OUTPUT_DIR/<id>.out).

Method, fitted on the 12 public practice snapshots:
  * Each game's daily visits are cleaned of spike episodes (a sudden >4x
    one-day jump to a level far above the pre-jump median, after which the
    series never exceeds the jump day: a one-day spike that fades) and of a
    lone max day towering over the series median.
  * A robust (Theil-Sen) log-slope r and a fitted current level L are
    computed from the cleaned series.
  * log(future daily / L) is modelled as normal with mean
    a + b*r + c*m + d*favorites_share, where m is the week's platform drift
    (median robust slope of the established games, visits >= 25000) and the
    coefficients (a, b, c, d, sigma) are interpolated by the number of
    non-zero days: young games have little usable history, so their slope
    counts for less and the week drift counts for more.
  * A game's breakout probability is P(log(future/level) >= log(need/30L)).
    Games that launched high and are already declining (fading launches)
    get a penalty: they decay to ~0.3x their level and never break out.
  * The list length k is chosen to maximise the expected NDCG score with
    B = sum of probabilities as the estimated breakout count, so quiet
    weeks get short lists and viral weeks get ten picks.
  * If the week looks like a no-breakout week (platform drift, total
    drift and share of growing established games all point down) and no
    game looks strong, the answer is the empty list.

Pure standard library, deterministic (no randomness anywhere).
"""

import json
import math
import os
import statistics

SPIKE_MULT = 12.0      # lone max day removed if > this x the series median
JUMP_MULT = 4.0        # spike-episode jump threshold
R_PRIOR = 0.05         # assumed slope for a game with a single day of data
R_MIN = -0.05
R_MAX = 0.25
DECAY_L = 800.0        # fading-launch penalty applies above this level
DECAY_N = 14           # ... and at most this many non-zero days
DECAY_PEN = 1.6        # log-units subtracted from the growth mean
B_SCALE = 1.15         # slope coefficient multiplier (fitted)
D_SCALE = 0.75         # favorites coefficient multiplier (fitted)
SIG_SCALE = 1.1        # uncertainty multiplier (fitted)
NONE_GATE = 0.6        # in a no-breakout week, need this P to list anything
MIN_P = 0.03           # never list a game below this probability
MAX_PICKS = 10

# Piecewise-linear anchors on n = number of non-zero days:
# (n, intercept a, slope b, week c, favorites d, sigma).
# Young games: slope barely matters, week drift matters a lot, wide sigma.
# Old games: slope is reliable, week drift matters little, tight sigma.
ANCHORS = [(3, -0.46, 1.33, 12.76, 8.16, 0.91),
           (7.5, -0.22, 4.99, 6.03, 4.80, 0.68),
           (13, -0.08, 7.47, 3.07, 1.51, 0.53)]


def theil_sen(xs, ys):
    """Median pairwise slope; robust to a single wild day."""
    slopes = []
    n = len(xs)
    for i in range(n):
        xi, yi = xs[i], ys[i]
        for j in range(i + 1, n):
            if xs[j] != xi:
                slopes.append((ys[j] - yi) / (xs[j] - xi))
    return statistics.median(slopes) if slopes else 0.0


def phi(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def clean_series(daily):
    """Drop spike episodes and lone spike days; return the cleaned series."""
    d = list(daily)
    for _ in range(2):
        cut = None
        for i in range(5, len(d)):
            if d[i - 1] > 0 and d[i] > JUMP_MULT * d[i - 1]:
                pre = [v for v in d[:i] if v > 0]
                if len(pre) >= 4:
                    med = statistics.median(pre)
                    if med > 0 and d[i] > JUMP_MULT * med:
                        seg = d[i:]
                        if seg and max(seg) <= d[i]:
                            cut = i
                            break
        if cut is None:
            break
        d = d[:cut]
    nz = [v for v in d if v > 0]
    if len(nz) >= 4:
        med = statistics.median(nz)
        if med > 0 and max(nz) > SPIKE_MULT * med:
            mi = d.index(max(d))
            if mi == len(d) - 1 or d[mi + 1] < d[mi]:
                d = d[:mi] + d[mi + 1:]
    return d


def week_stats(games):
    """Platform drift from the established games (visits >= 25000)."""
    slopes = []
    first3 = 0
    last3 = 0
    for g in games:
        if g.get("visits", 0) < 25000:
            continue
        d = g.get("daily_visits") or []
        first3 += sum(d[:3])
        last3 += sum(d[-3:])
        xs = [i for i, v in enumerate(d) if v > 0]
        if len(xs) >= 3:
            slopes.append(theil_sen(xs, [math.log(d[i]) for i in xs]))
    m = statistics.median(slopes) if slopes else 0.0
    drift3 = (last3 / first3) if first3 else 1.0
    fracpos = (sum(1 for s in slopes if s > 0.02) / len(slopes)) if slopes else 0.0
    return m, drift3, fracpos


def week_kind(m, drift3, fracpos):
    """Classify the week; two of three down-signals means no breakouts."""
    votes_none = (m < -0.017) + (drift3 < 0.93) + (fracpos < 0.08)
    if votes_none >= 2:
        return "none"
    if m > 0.015:
        return "viral"
    if m < -0.005:
        return "quiet"
    return "normal"


def game_features(g):
    """Robust slope, current level and favorites share for one game."""
    d = clean_series(g.get("daily_visits") or [])
    idxs = [i for i, v in enumerate(d) if v > 0]
    if not idxs:
        return None
    vals = [d[i] for i in idxs]
    n = len(idxs)
    if n >= 2:
        ys = [math.log(v) for v in vals]
        r = theil_sen(idxs, ys)
        rc = max(R_MIN, min(R_MAX, r))
        inter = statistics.median([y - rc * x for x, y in zip(idxs, ys)])
        last = len(d) - 1
        level = max(math.exp(inter + rc * last), float(vals[-1]))
    else:
        r = None
        level = float(vals[0])
    visits = g.get("visits", 0)
    favr = (g.get("favorites", 0) / visits) if visits else 0.0
    return {"n": n, "r": r, "level": level, "favr": favr, "visits": visits}


def interp(n, col):
    if n <= ANCHORS[0][0]:
        return ANCHORS[0][col]
    if n >= ANCHORS[-1][0]:
        return ANCHORS[-1][col]
    for i in range(len(ANCHORS) - 1):
        n0, n1 = ANCHORS[i][0], ANCHORS[i + 1][0]
        if n0 <= n <= n1:
            t = (n - n0) / (n1 - n0)
            return ANCHORS[i][col] + t * (ANCHORS[i + 1][col] - ANCHORS[i][col])
    return ANCHORS[-1][col]


def breakout_prob(feat, m):
    if feat is None:
        return 0.0
    need = 100000 - feat["visits"]
    if need <= 0 or feat["level"] <= 0:
        return 0.0
    n = feat["n"]
    a = interp(n, 1)
    b = interp(n, 2) * B_SCALE
    c = interp(n, 3)
    d = interp(n, 4) * D_SCALE
    sig = interp(n, 5) * SIG_SCALE
    r = feat["r"] if feat["r"] is not None else R_PRIOR
    r = max(R_MIN, min(R_MAX, r))
    mu = a + b * r + c * m + d * feat["favr"]
    if feat["r"] is not None and feat["r"] < 0 and feat["level"] > DECAY_L \
            and n <= DECAY_N:
        mu -= DECAY_PEN
    thr = math.log(need / (30.0 * feat["level"]))
    return phi((mu - thr) / sig)


def rank_snapshot(snap):
    games = snap.get("games") or []
    m, drift3, fracpos = week_stats(games)
    kind = week_kind(m, drift3, fracpos)
    scored = []
    for g in games:
        if g.get("visits", 0) >= 25000:
            continue
        gid = g.get("id")
        if not isinstance(gid, str):
            continue
        scored.append((breakout_prob(game_features(g), m), gid))
    scored.sort(key=lambda t: (-t[0], t[1]))
    if not scored:
        return []
    if kind == "none" and scored[0][0] < NONE_GATE:
        return []
    bhat = sum(p for p, _ in scored)
    disc = [1.0 / math.log2(i + 2) for i in range(18)]
    best_k, best_e = 0, 0.0
    for k in range(0, min(MAX_PICKS, len(scored)) + 1):
        if k > 0 and scored[k - 1][0] < MIN_P:
            break
        span = max(k, int(round(bhat)))
        den = sum(disc[:span]) if span > 0 else 1.0
        num = sum(scored[i][0] * disc[i] for i in range(k))
        e = num / den if den else 0.0
        if e > best_e:
            best_e, best_k = e, k
    return [gid for _, gid in scored[:best_k]]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "")
    if not in_dir or not out_dir:
        return
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            snap = json.load(fh)
        ranked = rank_snapshot(snap)
        out_name = name[:-3] + ".out"
        with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": ranked}) + "\n")


if __name__ == "__main__":
    main()
