# Roblox Breakout Radar

Ranks the undervisited Roblox games (under 25,000 visits) most likely to pass
100,000 visits within 30 days, for make.fun's **"Undervisited Radar: Rank the
Next Roblox Breakout"** bounty.

## How it runs

```
python3 -P -s main.py
```

with `MAKEFUN_INPUT_DIR` pointing at a directory holding one `<id>.in`
snapshot and `MAKEFUN_OUTPUT_DIR` pointing at a directory for the
`<id>.out` answer. Pure Python 3.13 standard library, offline, deterministic,
~0.1 s per snapshot (limit: 2 s).

Input: one line of JSON, `{"snapshot_date": "YYYY-MM-DD", "games": [...]}`,
each game carrying `id`, `name`, `creator`, `visits`, `favorites`,
`avg_session_min`, `days_since_release` and 14 daily visit counts.

Output: `{"ranked": ["g123", ...]}`, at most 10 eligible game ids, likeliest
first; the empty list when the week looks like one where nothing breaks out.

## How it works

1. **Clean the series.** Spike episodes are removed: a sudden >4x one-day
   jump to a level far above the pre-jump median, after which the series
   never exceeds the jump day (a one-day spike that fades within days), plus
   any lone max day towering over the series median. What is left is the
   game's real trajectory.
2. **Robust trend.** A Theil–Sen log-slope `r` and a fitted current level `L`
   are computed from the cleaned series.
3. **Breakout probability.** `log(future daily / L)` is modelled as normal
   with mean `a + b·r + c·m + d·favorites_share`, where `m` is the week's
   platform drift (median robust slope of the established games). The
   coefficients are interpolated by the number of non-zero days: a young
   game has little usable history, so its slope counts for less and the
   week drift counts for more. A game breaks out when its projected
   30-day gain reaches `100000 − visits`.
4. **Fading launches.** A young game that launched high and is already
   declining decays to ~0.3x its level and essentially never breaks out, so
   it gets a penalty.
5. **List length.** The number of picks maximises the expected NDCG score
   with the summed probabilities as the estimated breakout count — short
   lists in quiet weeks, ten picks in viral weeks.
6. **Empty weeks.** If the platform drift, the total drift and the share of
   growing established games all point down and no game looks strong, the
   answer is the empty list (a no-breakout week is only passed that way).

## Development score

All 13 public examples pass (checked with the kit's own checker):

| case | score | bar |
|------|------:|----:|
| ex1  | 1.000 | 1.0 |
| p01  | 0.613 | 0.4 |
| p02  | 0.469 | 0.4 |
| p03  | 0.765 | 0.4 |
| p04  | 0.553 | 0.4 |
| p05  | 0.553 | 0.4 |
| p06  | 0.479 | 0.4 |
| p07  | 0.697 | 0.4 |
| p08  | 0.791 | 0.4 |
| p09  | 0.700 | 0.4 |
| p10  | 1.000 | 0.4 |
| p11  | 1.000 | 0.4 |
| p12  | 1.000 | 0.4 |

Two runs write byte-identical output; every case runs in under 0.2 s.
