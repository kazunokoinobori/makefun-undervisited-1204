# Undervisited Radar: Rank the Next Roblox Breakout

A forecaster for make.fun's `u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4`
bounty ($500 in USDC). It reads one simulated snapshot of Roblox game records
and writes a ranked shortlist (at most 10) of the games under 25,000 total visits
most likely to pass 100,000 visits within the following 30 days.

## Run

```sh
# As the grader runs it (one case mounted at /input, fresh /output):
node main.ts
# Locally, on one practice case:
node main.ts --input <case>.in --output out/
```

The program reads the single `<id>.in` file in `/input` (or `--input <file>`) and
writes `/output/<id>.out` (`MAKEFUN_OUTPUT_DIR` or `--output`): JSON
`{"ranked": ["g123", ...]}`. Node 22, standard library only. Deterministic:
pure function of the snapshot, no network, no clock, no randomness.

## Model

Rebuilt 2026-12-05 as an ensemble of three rankers over 30 per-game features,
all fitted on the kit's 12 public practice snapshots (2,325 eligible games,
68 breakouts) and selected by leave-one-week-out cross-validation with the
competition's exact scoring formula (ensemble LOYO mean score 0.671, 11 of 12
practice weeks at bar 0.4, 9 of 12 at bar 0.6; the previous single-model entry
scored 0.621, 10 of 12 at 0.4, 4 of 12 at 0.6):

- **cur** — the previous entry's 19-feature linear score, kept as one member
  for diversity.
- **lg20** — logistic regression on all 30 features (L2 = 20), output as a
  breakout probability.
- **gbm** — gradient-boosted decision stumps (60 rounds, lr 0.15) on the same
  30 standardized features, output as a breakout probability.

The three members are combined by rank average (each member's descending order
contributes its 0-based rank; lowest total rank wins). Rank averaging tames
the members' individual misses: the stumps alone collapse on one practice
week (0.17) and the linear model alone on another, while the ensemble never
drops below 0.48 on any non-quiet practice week.

The 30 features: recent level, log-linear growth slope and R² over the
nonzero days, slope × R², recent momentum, favorites ratio, session length,
log age, old-game and tiny-history flags, last-day level, the week's platform
drift, level vs. the visits still needed to reach 100k, full-window slope/R²,
an end-spike measure, last-3-days vs. peak, a young-launch flag, momentum ×
slope, plus a second block added in the rebuild: last-7-days slope/R², slope
acceleration (second half minus first half), a damped exponential projection
of the 30-day total vs. 100k, the same total if the game simply stayed flat,
a one-day-spike ratio, the coefficient of variation of the last 7 days, last
day vs. 7-day mean, effective age in the window, favorites per daily visit,
and the effective growth rate used by the projection.

Two findings shaped the design:

- **New launches with 1–2 days of history are coin flips.** A 2-point fit is
  always R² = 1, so slope/R² are set to zero for segments under 4 days and
  those games are judged on level, favorites and session length only.
- **One-day spikes fade; steady growers and rising launches break out.**
  The R² term rewards smooth exponential growth; the momentum and end-spike
  terms penalize launches whose last days are already declining.

How many to pick comes from the models, not a fixed table: the pick count is
round(sum of the average lg20/gbm breakout probability over all eligible
games), clamped to 1..10. That sum is a calibrated estimate of the week's
breakout count (practice weeks: predicted 2.6–17.4 vs. true 0–16), so quiet
weeks pick ~3 and viral weeks pick 10. This fixed the previous entry's worst
structural flaw: a quiet week whose true breakouts included a game ranked
3rd was capped at 1 pick (score ceiling 0.469); it now picks 3 and scores
0.765. One guard stays rule-based: when the established games (visits ≥
25,000) show a falling platform (median drift < −0.015) and few of them
growing (grow fraction < 0.12), the week is one where nothing breaks out, so
the answer is the empty list — the only passing answer there.

One numerical subtlety: the fitted constants are kept at full double
precision, and a stump whose standardized value ties its threshold takes the
left branch (1e-9 tolerance). Rounding the constants to 6 decimals flipped
whole weeks of stump decisions, because feature 11 (the week's platform
drift) is constant within a snapshot, so its standardized value can coincide
exactly with a quantile threshold the fit derived from it.

## Dev grade (public examples, kit checker)

| case | picks | correct / breakouts | score | bar | result |
|------|------|--------------------|-------|-----|--------|
| ex1  | 1    | 1 / 1              | 1.000 | 1   | pass   |
| p01  | 3    | 0 / 2              | 0.000 | 0.4 | fail   |
| p02  | 3    | 2 / 2              | 0.531 | 0.4 | pass   |
| p03  | 3    | 2 / 3              | 0.765 | 0.4 | pass   |
| p04  | 5    | 2 / 5              | 0.485 | 0.4 | pass   |
| p05  | 5    | 2 / 4              | 0.553 | 0.4 | pass   |
| p06  | 7    | 5 / 7              | 0.689 | 0.4 | pass   |
| p07  | 10   | 8 / 15             | 0.695 | 0.4 | pass   |
| p08  | 10   | 9 / 14             | 0.936 | 0.4 | pass   |
| p09  | 10   | 7 / 16             | 0.785 | 0.4 | pass   |
| p10  | 0    | 0 / 0              | 1.000 | 0.4 | pass   |
| p11  | 0    | 0 / 0              | 1.000 | 0.4 | pass   |
| p12  | 0    | 0 / 0              | 1.000 | 0.4 | pass   |

12 of 13 pass; 92 of 100 dev points. The one failure is a quiet week whose
true breakouts rank 5th and 15th under the ensemble — one of them flat at the
snapshot, which nothing in the data shows. Mean practice score 0.703 (vs.
0.621 before the rebuild; the honest leave-one-week-out estimate is 0.671);
8 of 12 practice weeks clear the 0.6 bar (vs. 4 before). Hidden tests use
bars 0.2/0.4/0.6 spread evenly, so the gains at the 0.6 bar are the ones
that matter most.

## Follow-up experiments (2026-12-05, same day)

- GBM 60 → 80 rounds (lr 0.15, refit on the same 12 practice weeks): official
  grade-local unchanged at 92/100 (12/13, only p01 fails). No improvement on
  any case, so the 60-round model was kept — the proven config stays.
- Tie-tolerance guard (already in main.ts): stump thresholds are compared with
  a 1e-9 tolerance and constants kept at full double precision, because
  feature 11 (platform drift) is constant within a snapshot and its
  standardized value can coincide exactly with a quantile threshold.

## Files

- `main.ts` — the whole entry (entrypoint at the repository root).
- `LICENSE` — MIT.
- `.makefun/owner.json` — claim file naming the payout wallet.
