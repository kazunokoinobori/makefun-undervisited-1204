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

Fitted on the kit's 12 public practice snapshots (leave-one-week-out
cross-validation: 11 of 13 dev cases pass at bar 0.4, 84 of 100 dev points;
in-sample the TypeScript port reproduces the Python prototype exactly).

Per game, a log-linear fit of `log(daily visits)` over the days since its first
nonzero day gives a growth slope and an R² (smoothness). The score is a linear
combination of 19 features — recent level, slope, R², slope × R², recent
momentum, favorites ratio, session length, age, old-game flag, tiny-history
flag, last-day level, the week's platform drift, level vs. the visits still
needed to reach 100k, full-window slope/R², an end-spike measure, last-3-days
vs. peak, a young-launch flag, and momentum × slope — with weights fitted by
logistic regression on the practice set (`W` in `main.ts`).

Two findings shaped the design:

- **New launches with 1–2 days of history are coin flips.** A 2-point fit is
  always R² = 1, so slope/R² are set to zero for segments under 4 days and
  those games are judged on level, favorites and session length only.
- **One-day spikes fade; steady growers and rising launches break out.**
  The R² term rewards smooth exponential growth; the momentum and end-spike
  terms penalize launches whose last days are already declining.

How many to pick comes from the week's type, read off the established games
(visits ≥ 25,000): their growth fraction and median drift separate viral
weeks (pick 10), normal weeks (pick ~5–7), quiet weeks (pick ~2–4) and weeks
where nothing breaks out (pick none — an empty list is the only passing
answer there). A few games are flat at the snapshot and start rising only
after it; nothing in the snapshot shows that, so they are accepted misses.

## Dev grade (public examples, kit checker)

| case | picks | correct / breakouts | score | bar | result |
|------|------|--------------------|-------|-----|--------|
| ex1  | 1    | 1 / 1              | 1.000 | 1   | pass   |
| p01  | 1    | 0 / 2              | 0.000 | 0.4 | fail   |
| p02  | 4    | 2 / 2              | 0.363 | 0.4 | fail   |
| p03  | 1    | 1 / 3              | 0.469 | 0.4 | pass   |
| p04  | 4    | 2 / 5              | 0.553 | 0.4 | pass   |
| p05  | 5    | 2 / 4              | 0.509 | 0.4 | pass   |
| p06  | 7    | 4 / 7              | 0.500 | 0.4 | pass   |
| p07  | 10   | 6 / 15             | 0.543 | 0.4 | pass   |
| p08  | 10   | 9 / 14             | 0.936 | 0.4 | pass   |
| p09  | 10   | 5 / 16             | 0.581 | 0.4 | pass   |
| p10  | 0    | 0 / 0              | 1.000 | 0.4 | pass   |
| p11  | 0    | 0 / 0              | 1.000 | 0.4 | pass   |
| p12  | 0    | 0 / 0              | 1.000 | 0.4 | pass   |

11 of 13 pass; 84 of 100 dev points. The two failures are quiet weeks where
the true breakouts include a flat-at-snapshot game (p01) and two growers
ranked 3rd–4th whose correct picks sit below two false positives (p02).

## Files

- `main.ts` — the whole entry (entrypoint at the repository root).
- `LICENSE` — MIT.
- `.makefun/owner.json` — claim file naming the payout wallet.
