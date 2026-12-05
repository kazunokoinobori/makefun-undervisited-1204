// Undervisited Radar v2: rank the next Roblox breakout (Node 22, standard library only).
//
// Reads one simulated snapshot (/input/<id>.in, or --input <file>) and writes
// {"ranked": [...]} to /output/<id>.out (MAKEFUN_OUTPUT_DIR or --output).
// At most 10 ids, each an eligible game (visits < 25,000), likeliest breakout first.
//
// The model is an ensemble of three rankers over 30 per-game features, all fitted
// 2026-12-05 on the kit's 12 public practice snapshots (2,325 eligible games,
// 68 breakouts), and validated by leave-one-week-out cross-validation with the
// competition's exact scoring formula (mean score 0.671, 11 of 12 practice weeks
// at bar 0.4, 9 of 12 at bar 0.6; the previous single-model entry scored 0.621,
// 10 of 12 at 0.4, 4 of 12 at 0.6):
//
//  * "cur": the previous entry's 19-feature linear score (kept as one member for
//    diversity; its weights were fitted 2026-12-04 on the same practice set).
//  * "lg20": logistic regression on all 30 features (L2 = 20), output as a
//    breakout probability.
//  * "gbm": gradient-boosted decision stumps (60 rounds, lr 0.15) on the same
//    30 standardized features, output as a breakout probability.
//  The three members are combined by rank average (each member's descending
//  order contributes its 0-based rank; lowest total rank wins). Rank averaging
//  tames the members' individual misses: the stumps alone collapse on one
//  practice week (0.17) and the linear model alone on another, while the
//  ensemble never drops below 0.41 on any non-quiet practice week.
//
// The 30 features per game: recent level, log-linear growth slope and R^2 over
// the nonzero days, slope x R^2, recent momentum, favorites ratio, session
// length, log age, old-game and tiny-history flags, last-day level, the week's
// platform drift, level vs. the visits still needed to reach 100k, full-window
// slope/R^2, an end-spike measure, last-3-days vs. peak, a young-launch flag,
// momentum x slope, plus the new second block: last-7-days slope/R^2, slope
// acceleration (second half minus first half), a damped exponential projection
// of the 30-day total vs. 100k, the same total if the game simply stayed flat,
// a one-day-spike ratio, the coefficient of variation of the last 7 days,
// last day vs. 7-day mean, effective age in the window, favorites per daily
// visit, and the effective growth rate used by the projection. New launches
// with fewer than 4 nonzero days get no slope/R^2 (a 2-point fit is always
// R^2 = 1), so they are judged on level, favorites and session length only.
//
// How many to pick comes from the models, not a fixed table: the pick count is
// round(sum of the average lg20/gbm breakout probability over all eligible
// games), clamped to 1..10. That sum is a calibrated estimate of the week's
// breakout count (practice weeks: predicted 2.6-17.4 vs. true 0-16), so quiet
// weeks pick ~3 and viral weeks pick 10, and a week whose true breakouts
// include a game ranked 3rd is no longer capped at 1 pick. One guard stays
// rule-based: when the established games (visits >= 25,000) show a falling
// platform (median drift < -0.015) and few of them growing (grow fraction
// < 0.12), the week is one where nothing breaks out, so the answer is the
// empty list — the only passing answer there.
//
// Determinism: pure function of the snapshot. No network, no clock, no randomness.
import { mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { basename, join } from 'node:path';

type Game = {
  id: string;
  name: string;
  creator?: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

/** Previous entry's linear weights over the first 19 features. */
const W_CUR = [
  -2.726, 1.338, 0.272, 1.759, -0.579, 1.32, 1.103, -2.089, -1.475, 0.78, 1.128,
  1.637, 3.879, -0.699, 0.103, 0.82, 0.703, 0.325, 0.603,
];

/** Logistic regression on all 30 features (L2 = 20), fitted on the 12 practice
 * snapshots. Features are standardized with FEAT_MU / FEAT_SD first. */
const LG_W = [
  0.19721150564067003, 0.21357866757468064, -0.021102916661805516, 0.5184494672708194,
  -0.24955845427883178, 0.3014186776100216, 0.24055350563323927, -0.038887440621169486,
  -0.15496083226493432, 0.1826814811466835, 0.2919209424066358, 0.46154095146053326,
  0.284327778861364, -0.22982308821021996, 0.018837981449118663, 0.03789494748249502,
  0.1795249810863827, 0.006580509260515693, -0.012798279409813937, -0.06702043211783461,
  0.04360119934441635, -0.0809924043555379, 0.1607601140092422, 0.18544657009404483,
  -0.27734362014415426, -0.09365913571407669, 0.3207649757844981, -0.09168211835723908,
  -0.02148481000992536, -0.06194914378546943,
];
const LG_B = -4.608591556280375;

/** Shared standardization of the 30 features (means / sds over the practice set).
 * The GBM below was fitted on the same standardized features. */
const FEAT_MU = [
  0.6731755348414686, 0.04676275563100539, 0.3657259908291599, 0.06503706402797599,
  0.092660995801834, 0.26233605003008503, 0.34699892473118255, 0.7303369991130962,
  0.3036559139784946, 0.056344086021505375, 0.6753594381916208, -0.010404892843685516,
  -0.837881698176934, 0.3611221139918327, 0.40922914188474413, 0.04811239177385432,
  0.6406094978947476, 0.15741935483870967, 0.04309620002874316, 0.3410849248469195,
  0.4083475209493516, 0.10686404214310387, -0.36236445549579127, -0.7372354103017911,
  0.22041952244749213, 0.23180566552855517, 0.05170462987991649, 0.8222698742390085,
  0.18103206176954295, 0.3522100741960511,
];
const FEAT_SD = [
  0.2208732049983199, 0.24490726427093928, 0.33565810200798496, 0.14128471397600545,
  1.2047158624142553, 0.1492348756331835, 0.1918787891806703, 0.2961813001089937,
  0.45983584114773396, 0.23058497447378823, 0.22442979794556278, 0.3813775034032475,
  0.2452547009321427, 0.5864562033983419, 0.30004341039817783, 0.6171855793297609,
  0.21763157157743895, 0.3641956922991577, 0.12255175561327335, 0.7181197797907565,
  0.30356282458134864, 0.6273479909665747, 0.7416502457234665, 0.2706100350417901,
  0.24887018271189595, 0.24629539398069972, 0.29668010229210856, 0.17025512310284152,
  0.15059139150571021, 0.6886264767824485,
];

/** Gradient-boosted stumps (60 rounds, lr 0.15) on the standardized features.
 * (An 80-round refit was tried 2026-12-05: grade-local unchanged at 92/100,
 * so the 60-round fit was kept.)
 * Each stump is [feature index, threshold, value if <= threshold, value if >].
 * The raw score starts at GBM_BASE and each stump subtracts lr * its value.
 * Constants are kept at full double precision: rounding them to 6 decimals
 * flipped whole weeks of branch decisions, because feature 11 (the week's
 * platform drift) is constant within a snapshot, so its standardized value
 * can coincide exactly with a quantile threshold the fit derived from it.
 * The comparison below carries a 1e-9 tolerance for the same reason: a value
 * that ties a threshold takes the left branch, as in the fitting prototype. */
const GBM_BASE = -3.5022840716414287;
const GBM_LR = 0.15;
const GBM_STUMPS: ReadonlyArray<readonly [number, number, number, number]> = [
  [3, 2.433456643528615, 0.4558680821927125, -8.603048935739386],
  [10, 1.0704404644728802, 0.6231040152595971, -2.8068564786613504],
  [22, 0.03658989637984861, 0.8618914564417814, -1.1215907394968658],
  [3, 1.4025773715695304, 0.544922385838238, -1.581080376368457],
  [10, 0.5797795189219488, 0.8214798648259719, -0.857545375418417],
  [12, -0.10112461157165697, 0.8415718389265016, -0.6125877406663535],
  [22, 0.3504635150322382, 0.6563227887528865, -0.6710434337011776],
  [5, 0.11070743905176883, 0.6088423325631293, -0.7078439742404949],
  [11, 0.05906034484620406, 0.6204505621989417, -0.6847893152235477],
  [26, 0.016181607869276696, 0.7999923158972725, -0.4401915744958167],
  [12, -0.10112461157165697, 0.7904987998263371, -0.41883124506675307],
  [5, 0.11070743905176883, 0.5645016387219102, -0.555253326778901],
  [11, -0.18752956673682677, 0.753452125655504, -0.3909615987024264],
  [12, -0.10112461157165697, 0.7549922802453892, -0.33970294549765184],
  [14, 1.263493722290196, 0.3526791446400035, -0.8031353626478654],
  [7, 0.41824830023553006, -0.2095280928614792, 1.0502716897728535],
  [1, -0.3243798593112591, 1.029493724696941, -0.21761093091798228],
  [5, -0.18569635225558187, 0.606460405584316, -0.3864767079542747],
  [10, 0.8921237958524773, 0.4872265460966531, -0.43567003829273193],
  [11, -0.18752956673682677, 0.6924570168003605, -0.29634909890492633],
  [7, 0.41824830023553006, -0.17606679687469284, 1.0517577977425194],
  [1, -0.3243798593112591, 1.0292685017603531, -0.17967214955222816],
  [6, 0.2762216475053552, 0.3829622978512487, -0.5236239179332247],
  [7, 0.41824830023553006, -0.15096018006601877, 1.049023376134209],
  [11, -1.0635195178667436, 1.0404090517415425, -0.15308737475135234],
  [5, -0.31711731690785866, 0.5875748688459963, -0.28097846889882655],
  [1, -0.3243798593112591, 1.027002494895473, -0.15218821500101248],
  [24, 1.6362373532918664, -0.1481554388918854, 1.0082739963334169],
  [12, -0.10112461157165697, 0.6678399073362385, -0.23127528415427673],
  [11, -1.0635195178667436, 1.0395540893530677, -0.13032013404127563],
  [1, -0.3243798593112591, 1.0253935083088614, -0.12954612893572848],
  [24, 1.6362373532918664, -0.13508069829289351, 0.9903860142437432],
  [10, 1.0704404644728802, 0.3574366946990113, -0.3983119145092647],
  [5, -0.31711731690785866, 0.5566972712589254, -0.24990483422602686],
  [7, 0.41824830023553006, -0.11343032272710657, 1.0403921342523808],
  [1, -0.3243798593112591, 1.023094961459765, -0.11485194920755204],
  [11, -1.0635195178667436, 1.0369748870238027, -0.11070992923945795],
  [24, 1.6362373532918664, -0.11682953973503823, 0.9691908061191952],
  [0, -0.3531978937833727, 1.0307650145796232, -0.10640391503497947],
  [6, 0.2762216475053552, 0.3186064092192292, -0.37618910876448725],
  [1, -0.3243798593112591, 1.0154045874781088, -0.09816885530882616],
  [5, -0.8766270274721178, 0.8084764464642478, -0.12503027506205652],
  [11, -1.0635195178667436, 1.0295495765374827, -0.09545951318419757],
  [24, 1.6362373532918664, -0.10526442468047663, 0.9464273502698867],
  [22, 0.3504635150322382, 0.4269574023822424, -0.25332834648509955],
  [0, -0.3531978937833727, 1.0177712478941496, -0.08922977447142577],
  [14, -0.6387547663280856, -0.7780495664776877, 0.13538206653836213],
  [11, 0.2234705858662, 0.31052904858412705, -0.31562857603353855],
  [6, -0.9224517492890938, 0.7826506443742535, -0.12072438210463642],
  [24, 1.6362373532918664, -0.09597024661218287, 0.9246893971989162],
  [10, 1.0704404644728802, 0.3052350876519679, -0.31057776138782117],
  [1, -0.3243798593112591, 0.999939471790078, -0.08427722255440546],
  [6, 0.7713258766161056, 0.18581515737418963, -0.4958807171604748],
  [11, -1.0635195178667436, 1.0131042261102972, -0.08115930021637481],
  [7, 0.41824830023553006, -0.07968581131437241, 1.006212351964365],
  [23, -0.8929544370792368, 0.7569661938196137, -0.1056646243007361],
  [14, -0.6387547663280856, -0.6864893183012762, 0.12774165843966068],
  [5, -0.8766270274721178, 0.7522707877887242, -0.10276952341832228],
  [24, 1.6362373532918664, -0.08402662189433709, 0.8984079814020948],
  [22, 0.3504635150322382, 0.37623932216917433, -0.20779630472162586],
];

const clamp = (v: number, lo: number, hi: number): number => Math.min(hi, Math.max(lo, v));

const sigmoid = (z: number): number => 1 / (1 + Math.exp(-clamp(z, -30, 30)));

/** Slope and R^2 of a log-linear fit of log(max(v,1)) over the segment. */
function loglin(seg: number[]): { slope: number; r2: number } {
  const w = seg.length;
  if (w < 2) return { slope: 0, r2: 0 };
  const ys = seg.map((v) => Math.log(Math.max(v, 1)));
  const mx = (w - 1) / 2;
  const my = ys.reduce((a, b) => a + b, 0) / w;
  let den = 0;
  let num = 0;
  for (let i = 0; i < w; i++) {
    den += (i - mx) ** 2;
    num += (i - mx) * (ys[i]! - my);
  }
  const slope = den === 0 ? 0 : num / den;
  let ssRes = 0;
  let ssTot = 0;
  for (let i = 0; i < w; i++) {
    const pred = my + slope * (i - mx);
    ssRes += (ys[i]! - pred) ** 2;
    ssTot += (ys[i]! - my) ** 2;
  }
  const r2 = ssTot > 0 ? 1 - ssRes / ssTot : 0;
  return { slope, r2 };
}

function median(xs: number[]): number {
  if (xs.length === 0) return 0;
  const s = [...xs].sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 === 1 ? s[mid]! : (s[mid - 1]! + s[mid]!) / 2;
}

function sum(xs: number[]): number {
  return xs.reduce((a, b) => a + b, 0);
}

function mean(xs: number[]): number {
  return xs.length === 0 ? 0 : sum(xs) / xs.length;
}

/** Population standard deviation. */
function stdPop(xs: number[]): number {
  if (xs.length === 0) return 0;
  const m = mean(xs);
  return Math.sqrt(sum(xs.map((v) => (v - m) ** 2)) / xs.length);
}

/** The 30 model features for one eligible game, in the order the fitted
 * weights and stumps expect. */
function features(g: Game, drift: number): number[] {
  const d = g.daily_visits;
  if (d.length === 0) return new Array<number>(30).fill(0);
  const nz = d.filter((v) => v > 0).length;
  let firstNz = 0;
  for (let i = 0; i < d.length; i++) {
    if (d[i]! > 0) {
      firstNz = i;
      break;
    }
  }
  const seg = d.slice(firstNz);
  const L = seg.length;
  let s = 0;
  let r2 = 0;
  if (L >= 4) {
    const fit = loglin(seg);
    s = fit.slope;
    r2 = fit.r2;
  }
  const full = loglin(d);
  const last3 = sum(d.slice(-3)) / Math.min(3, d.length);
  const last = d[d.length - 1] ?? 0;
  let prev3: number;
  if (L >= 6) prev3 = sum(seg.slice(-6, -3)) / 3;
  else if (L >= 4) prev3 = sum(seg.slice(0, L - 3)) / Math.max(L - 3, 1);
  else prev3 = last3;
  const mom = Math.log((last3 + 1) / (prev3 + 1));
  const fav = Math.min(g.favorites / Math.max(g.visits, 1), 0.25);
  const sess = Math.min(g.avg_session_min, 40) / 40;
  const days = g.days_since_release;
  const need = (100000 - g.visits) / 30;
  let endSpike = 0;
  if (L >= 4) {
    endSpike = Math.log(
      (sum(seg.slice(-2)) / 2 + 1) / (sum(seg.slice(0, -2)) / Math.max(L - 2, 1) + 1),
    );
  }
  const peakRatio = last3 / Math.max(Math.max(...seg), 1);
  // Second block: recent-window dynamics and a damped projection.
  const s7fit = loglin(d.slice(-7));
  const s7 = s7fit.slope;
  const r27 = s7fit.r2;
  const sFirst = loglin(d.slice(0, 7)).slope;
  const sSecond = loglin(d.slice(-7)).slope;
  const gEff = clamp(0.6 * s7 + 0.4 * drift, -0.05, 0.35);
  let lv = last3;
  let proj = 0;
  for (let i = 0; i < 30; i++) {
    lv *= Math.exp(gEff);
    proj += lv;
  }
  const projTotal = g.visits + proj;
  const flatTotal = g.visits + 30 * last3;
  const nzSeg = seg.filter((v) => v > 0);
  const medNz = median(nzSeg);
  const spikeRatio = Math.max(...seg) / Math.max(medNz, 1);
  const last7 = d.slice(-7);
  const cv7 = stdPop(last7) / Math.max(mean(last7), 1);
  const lastVs7 = Math.log((last + 1) / (mean(last7) + 1));
  const favPerDay = g.favorites / Math.max(last3, 1);
  return [
    Math.log(last3 + 1) / 7, // 0 level
    clamp(s, -0.2, 0.6) * 3, // 1 slope over nonzero days
    r2, // 2 R^2 over nonzero days
    Math.max(s, 0) * r2 * 3, // 3 slope x R^2
    mom * 2, // 4 recent momentum
    fav * 5, // 5 favorites ratio
    sess, // 6 session length
    Math.log(days + 1) / 5, // 7 log age
    days >= 100 ? 1 : 0, // 8 old game
    nz <= 2 ? 1 : 0, // 9 tiny history
    Math.log(last + 1) / 7, // 10 last-day level
    drift * 20, // 11 week drift
    clamp(Math.log((last3 + 1) / need), -3, 3) / 3, // 12 level vs need
    clamp(full.slope, -0.2, 0.6) * 3, // 13 full-window slope
    full.r2, // 14 full-window R^2
    endSpike, // 15 end spike
    peakRatio, // 16 last 3 days vs peak
    days <= 6 ? 1 : 0, // 17 young launch
    Math.min(Math.max(mom, 0), 1) * Math.max(s, 0) * 3, // 18 momentum x slope
    clamp(s7, -0.2, 0.6) * 3, // 19 recent-7-days slope
    r27, // 20 recent-7-days R^2
    clamp(sSecond - sFirst, -0.6, 0.6) * 2, // 21 slope acceleration
    clamp(Math.log(Math.max(projTotal, 1) / 100000), -3, 3) / 3, // 22 projected total vs 100k
    clamp(Math.log(Math.max(flatTotal, 1) / 100000), -3, 3) / 3, // 23 flat total vs 100k
    clamp(Math.log(spikeRatio), 0, 3) / 3, // 24 one-day-spike ratio
    clamp(cv7, 0, 2) / 2, // 25 CV of last 7 days
    clamp(lastVs7, -2, 2) / 2, // 26 last day vs 7-day mean
    Math.log(L + 1) / 3, // 27 effective age in window
    clamp(Math.log(favPerDay + 1), 0, 6) / 6, // 28 favorites per daily visit
    clamp(gEff, -0.05, 0.35) * 5, // 29 effective growth (projection rate)
  ];
}

/** Week type from the established games (visits >= 25,000). */
function weekStats(games: Game[]): { growFrac: number; drift: number; strong: number } {
  const est = games.filter((g) => g.visits >= 25000);
  let grow = 0;
  const slopes: number[] = [];
  for (const g of est) {
    const d = g.daily_visits;
    if (d.length >= 14 && sum(d.slice(0, 7)) > 0) {
      if (sum(d.slice(-7)) > sum(d.slice(0, 7)) * 1.1) grow++;
      slopes.push(Math.log(Math.max(sum(d.slice(-7)), 1) / Math.max(sum(d.slice(0, 7)), 1)) / 7);
    }
  }
  const growFrac = est.length === 0 ? 0 : grow / est.length;
  const drift = median(slopes);
  let strong = 0;
  for (const g of games) {
    if (g.visits >= 25000) continue;
    const d = g.daily_visits;
    let firstNz = 0;
    for (let i = 0; i < d.length; i++) {
      if (d[i]! > 0) {
        firstNz = i;
        break;
      }
    }
    const fit = loglin(d.slice(firstNz));
    if (fit.slope > 0.08 && fit.r2 > 0.6) strong++;
  }
  return { growFrac, drift, strong };
}

/** Logistic-regression breakout probability from the 30 standardized features. */
function lgProb(f: number[]): number {
  let z = LG_B;
  for (let i = 0; i < LG_W.length; i++) {
    z += LG_W[i]! * ((f[i]! - FEAT_MU[i]!) / FEAT_SD[i]!);
  }
  return sigmoid(z);
}

/** Gradient-boosted-stumps breakout probability from the 30 standardized features. */
function gbmProb(f: number[]): number {
  const xs = f.map((v, i) => (v - FEAT_MU[i]!) / FEAT_SD[i]!);
  let raw = GBM_BASE;
  for (const [j, t, vl, vr] of GBM_STUMPS) {
    // 1e-9 tie tolerance: a standardized value that ties its threshold
    // (feature 11, the week's drift, is constant within a snapshot, so its
    // value can coincide exactly with a quantile threshold) takes the left
    // branch, as in the fitting prototype.
    raw -= GBM_LR * (xs[j]! <= t + 1e-9 ? vl : vr);
  }
  return sigmoid(raw);
}

/** Rank-average the members' descending orders. Node's sort is stable, so ties
 * keep the snapshot's input order, exactly as the validating prototype did. */
function rankAverage(members: number[][]): number[] {
  const n = members[0]!.length;
  const rankSum = new Array<number>(n).fill(0);
  for (const scores of members) {
    const order = [...Array(n).keys()].sort((a, b) => scores[b]! - scores[a]!);
    order.forEach((idx, rank) => {
      rankSum[idx]! += rank;
    });
  }
  return [...Array(n).keys()].sort((a, b) => rankSum[a]! - rankSum[b]!);
}

function arg(name: string): string | null {
  const at = process.argv.indexOf(`--${name}`);
  if (at >= 0 && at + 1 < process.argv.length) return process.argv[at + 1]!;
  const eq = process.argv.find((a) => a.startsWith(`--${name}=`));
  return eq === undefined ? null : eq.slice(name.length + 3);
}

function main(): void {
  // Mounts arrive as env vars (MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR) on the
  // process driver; in the docker sandbox they are mounted at /input and /output.
  const inputDir =
    process.env.MAKEFUN_INPUT_DIR ?? process.env.INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const inputArg = arg('input');
  const outputArg = arg('output');
  let inPath: string;
  let caseId: string;
  if (inputArg !== null) {
    inPath = inputArg;
    caseId = basename(inPath).replace(/\.in$/, '');
  } else {
    const files = readdirSync(inputDir)
      .filter((f) => f.endsWith('.in'))
      .sort();
    if (files.length === 0) {
      process.stderr.write(`undervisited radar: no .in file in ${inputDir}\n`);
      process.exit(2);
    }
    caseId = files[0]!.replace(/\.in$/, '');
    inPath = join(inputDir, files[0]!);
  }
  const outDir = outputArg ?? outputDir;
  const snapshot = JSON.parse(readFileSync(inPath, 'utf8')) as {
    snapshot_date: string;
    games: Game[];
  };
  const games = snapshot.games ?? [];
  const eligible = games.filter((g) => g.visits < 25000);
  const { growFrac, drift } = weekStats(games);
  const feats = eligible.map((g) => features(g, drift));

  // The three ensemble members.
  const sCur = feats.map((f) => {
    let total = 0;
    for (let i = 0; i < W_CUR.length; i++) total += W_CUR[i]! * f[i]!;
    return total;
  });
  const sLg = feats.map((f) => lgProb(f));
  const sGbm = feats.map((f) => gbmProb(f));
  const order = rankAverage([sCur, sLg, sGbm]);

  // How many to pick: the models' own estimate of this week's breakout count,
  // unless the week reads as one where nothing breaks out (empty list wins).
  let k = 0;
  if (!(drift < -0.015 && growFrac < 0.12)) {
    let totalProb = 0;
    for (let i = 0; i < eligible.length; i++) {
      totalProb += 0.5 * sLg[i]! + 0.5 * sGbm[i]!;
    }
    k = clamp(Math.round(totalProb), 1, 10);
  }
  const ranked = order.slice(0, k).map((i) => eligible[i]!.id);
  mkdirSync(outDir, { recursive: true });
  writeFileSync(join(outDir, `${caseId}.out`), `${JSON.stringify({ ranked })}\n`);
}

main();
