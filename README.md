# Undervisited Radar: Rank the Next Roblox Breakout

An offline program that reads one snapshot of Roblox game records and
writes a ranked shortlist of the small games (under 25,000 total
visits) most likely to pass 100,000 visits within the next 30 days.

## What it does

Each eligible game is described by 30 numbers drawn from its last 14
days of daily visits, its favorites, its session length and its age:

- recent growth: the slope of the last 7 days, the slope of all 14,
  and how the slope itself is changing;
- steadiness: how well a straight line fits the last week, and how
  much the daily counts wobble around their mean;
- spike checks: the biggest single day against the total, and the
  last day against the weekly mean, so a one-day flash does not pass
  for real growth;
- staying power: the share of visits that became favorites, the
  average session length, and the effective age of the game;
- forward look: a damped 30-day projection of total visits (growth
  fading a little each day) and the flat alternative of holding the
  current daily pace, both measured against the 100,000 mark;
- platform context: how the established games' visits drifted across
  the two weeks, and what share of them is still growing.

Three models read those numbers. A linear score over the first 19
features. A logistic regression over all 30 (L2 = 5). Sixty rounds of
boosted single-feature stumps at a learning rate of 0.15. Each model
ranks the eligible games on its own, and the final order averages the
three ranks, so a week that breaks one model cannot sink the entry.

How many games to name is decided by the models, not fixed: add up
the average breakout probability (logistic and boosted) over the
eligible games, round it, keep it between 1 and 10. When the
established games are drifting down hard (relative drift below
-0.12), the week is treated as a dead one and the answer is an empty
list — naming games on a week where nothing breaks out scores zero.

## The fitted numbers

The weights, means, scales and stump cutoffs in `main.ts` were fitted
on the 12 public practice weeks (three quiet, three normal, three
viral, three with no breakouts). In-sample, this build scores 88 of
96 practice points (11 of 12 weeks at the 0.4 bar). The one week it
misses is the known hard case whose winners are flat at snapshot time
and only start rising afterwards, which nothing in the snapshot shows.

## Running it

The program takes a snapshot file and writes its answer as JSON:

```sh
node main.ts /input/p01.in /output/p01.out
```

With no arguments it reads the single `.in` file in `/input` and
writes `/output/<id>.out`. The answer is `{"ranked": ["g123", ...]}`:
at most 10 ids, each an eligible game in the snapshot, likeliest
first; an empty list when the week looks dead. It needs no network,
no clock and no randomness, and runs well inside the 2-second cap.

## Files

- `main.ts` — the whole program: feature extraction, the three
  models, the rank-average ensemble, the pick-count rule and the
  empty-week rule.
- `LICENSE` — MIT.

## Revision note

The logistic regressions use L2 = 5 rather than the first guess of
20: on the practice weeks the lighter penalty lifts the viral weeks
(p07 crosses the 0.4 bar, p09 gains) without moving the quiet or
empty weeks. The empty-week cut at -0.12 sits mid-gap between the
no-breakout weeks (near -0.18) and the weakest breakout week (near
-0.07).
