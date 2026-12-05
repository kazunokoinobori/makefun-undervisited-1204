// Undervisited Radar — rank the Roblox games most likely to break out.
//
// Reads one snapshot (a JSON object with a "games" list; each game has
// total visits, favorites, average session length, days since release
// and 14 daily visit counts, oldest first) and writes a ranked list of
// at most 10 eligible game ids (total visits under 25,000) expected to
// pass 100,000 visits within the next 30 days, likeliest first.
//
// How it decides: every eligible game is turned into 30 numbers
// describing its recent shape — how fast the last week is growing,
// how steady that growth is, whether it is a one-day spike, how its
// favorites and session length look, and where the whole platform is
// heading. Three small models read those numbers: a 19-feature linear
// score, a 30-feature logistic regression, and 60 rounds of boosted
// single-feature stumps. Each model ranks the games; the final order
// averages the three ranks, so no single model can dominate. The
// number of picks comes from the models' own breakout probabilities:
// add up the average probability over the eligible games, round it,
// keep it between 1 and 10. When the established games (25,000 visits
// or more) are drifting down hard, the week is a dead one and the
// answer is an empty list.
//
// The fitted numbers below come from the 12 public practice weeks.
// Nothing here reads the network, the clock or any randomness: the
// same snapshot always gives the same answer.
//
// Input: /input/<id>.in (or argv[2]); output: /output/<id>.out
// (or argv[3]). Both are single-line JSON.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const ELIGIBLE_MAX = 25000;
const BREAKOUT_TARGET = 100000;
const DRIFT_EMPTY = -0.12;
const TIE_EPS = 1e-9;

// ---- Fitted constants (from the 12 public practice weeks) ----

// Linear score: 19 weights, intercept, and the per-feature mean/scale
// used to standardise the first 19 features before scoring.
const LINEAR_WEIGHTS = [
  0.08406285503675305,
  0.6979825686957934,
  0.3826081316344144,
  0.6567506941816805,
  1.1760596981216553,
  0.6875713560264302,
  0.20744150097538794,
  -0.18103729137589847,
  -0.06859574807095337,
  -0.8676447326121837,
  -0.48439849368313953,
  -0.30057462394042894,
  0.29358105911832916,
  0.5820340492788907,
  0.4274426278993334,
  -0.08183197413476505,
  0.24887195756868996,
  -0.3670188536616695,
  0.5332825374309931,
];
const LINEAR_BIAS = -5.088393255600379;
const LINEAR_MEAN = [
  8.06029058782559,
  4.624822707388195,
  4.445358573169302,
  0.08584114479103584,
  0.08199736495038386,
  0.3861680351452377,
  0.07720222211886188,
  1.4034863161485676,
  0.7064351235168762,
  0.4739525166030247,
  0.7400379318677398,
  0.20543717848562376,
  11.215622739602964,
  1.369390730892297,
  0.052467210006016916,
  1.121774846351837,
  13.898709677419369,
  3.5727746340272803,
  0.8522580645161282,
];
const LINEAR_SCALE = [
  1.3149902098839394,
  1.5022400151672886,
  1.4294763873146095,
  0.22763002522153516,
  0.13557552186670585,
  0.29402286034247527,
  0.2586646348343548,
  2.5980435007626164,
  2.010547046265298,
  0.5280774949767808,
  0.7916489275275261,
  0.1826254244689659,
  102.32845465365318,
  1.1922852176762284,
  0.029846974926636672,
  0.8011431907127681,
  7.748135707201991,
  1.5817431155028097,
  0.2876971381497669,
];

// Logistic regression: 30 weights, intercept, and the per-feature
// mean/scale for all 30 features. Trained with L2 = 5.
const LOGIT_WEIGHTS = [
  0.15807813933609288,
  0.5771890899979394,
  0.43529074170678117,
  0.36293639455004134,
  0.5586588400661049,
  0.49502620386111945,
  0.1275593577821614,
  -0.4448824827583893,
  -0.16316905960848324,
  -0.739735482948455,
  -0.5263998780578557,
  -0.28455514535042015,
  0.23142446766230862,
  0.22187860283279168,
  0.4600722506751211,
  -0.12113817498049405,
  0.30854979339712646,
  -0.275531441075472,
  0.4708973905759052,
  0.425117271346683,
  0.052074025300158464,
  0.2516193295791913,
  0.26567440827143274,
  0.6218383770427215,
  0.16558267614214406,
  0.6023484968071801,
  -0.2810203784325475,
  0.4426988053143831,
  -0.24884361301236424,
  0.550834278244883,
];
const LOGIT_BIAS = -5.558080526467687;
const LOGIT_MEAN = [
  8.06029058782559,
  4.624822707388195,
  4.445358573169302,
  0.08584114479103584,
  0.08199736495038386,
  0.3861680351452377,
  0.07720222211886188,
  1.4034863161485676,
  0.7064351235168762,
  0.4739525166030247,
  0.7400379318677398,
  0.20543717848562376,
  11.215622739602964,
  1.369390730892297,
  0.052467210006016916,
  1.121774846351837,
  13.898709677419369,
  3.5727746340272803,
  0.8522580645161282,
  -2.6149852399607845,
  -1.1744403484524446,
  0.07962270979846267,
  0.11690195195147289,
  0.4604672714757714,
  0.22465963849381781,
  0.08608294930875575,
  2.882637871047852,
  1.9975883398809604,
  0.24600457634408637,
  0.6326268476173019,
];
const LOGIT_SCALE = [
  1.3149902098839394,
  1.5022400151672886,
  1.4294763873146095,
  0.22763002522153516,
  0.13557552186670585,
  0.29402286034247527,
  0.2586646348343548,
  2.5980435007626164,
  2.010547046265298,
  0.5280774949767808,
  0.7916489275275261,
  0.1826254244689659,
  102.32845465365318,
  1.1922852176762284,
  0.029846974926636672,
  0.8011431907127681,
  7.748135707201991,
  1.5817431155028097,
  0.2876971381497669,
  1.2489617543597293,
  3.216388408430264,
  0.1904141869544758,
  0.2902472481283436,
  0.1886017077312909,
  1.2874912485801657,
  0.21586788188188105,
  2.564792179020115,
  2.5026273118470574,
  0.2552016357106272,
  0.21533868260109232,
];

// Boosted stumps: 60 rounds, learning rate 0.15. Each stump is
// [feature index, threshold, value when at or below, value when above].
// The running total starts at the base below and is passed through
// the logistic function to give a breakout probability.
const BOOST_BASE = -3.5022840716414287;
const BOOST_RATE = 0.15;
const STUMPS: Array<[number, number, number, number]> = [
  [20, -1.263931581194754, -0.8583219382698768, 1.8859419132112314],
  [5, 0.7835160995883419, -0.4280938117744254, 2.6744448837696497],
  [20, -1.263931581194754, -0.8305596286357158, 1.15862956410447],
  [22, 0.20570952721642954, -0.5505469688975312, 1.299733934712042],
  [20, -1.263931581194754, -0.8016790989789755, 0.8162369008401199],
  [27, 1.594198337797533, -0.7164009837886289, 0.6964105828894118],
  [23, 0.4690265486725664, -0.6088382601740181, 0.7590160058637196],
  [1, 4.75112409861117, -0.8212398836428523, 0.5082274633394007],
  [5, 0.7835160995883419, -0.36219062112424727, 1.10763062655213],
  [14, 0.04692473559913749, -0.6290292679976713, 0.5410881344581312],
  [23, 0.4563106796116505, -0.7399996403288035, 0.44852327075167187],
  [2, 4.050790541211627, -0.9363133272592952, 0.33903465741556343],
  [13, 1.0888888888888888, -0.7516605804768713, 0.4042397499109178],
  [2, 4.050790541211627, -0.9207172885590902, 0.2797172598098449],
  [17, 4.110873864173311, 0.2528522089868592, -0.968322257255161],
  [23, 0.4563106796116505, -0.7000775323079682, 0.34518384431230403],
  [14, 0.06297357580990412, -0.39537285764882324, 0.647415672698015],
  [20, -1.263931581194754, -0.681860133501693, 0.33610050550705706],
  [16, 15.5, -0.40839818265209793, 0.5274867972098015],
  [2, 4.050790541211627, -0.8983142741028088, 0.21980746651563973],
  [13, 1.0315789473684212, -0.7581606163002749, 0.26435326934006104],
  [17, 4.110873864173311, 0.19131048328967423, -0.9536175791812841],
  [23, 0.4563106796116505, -0.6521626287038409, 0.2699969873590636],
  [14, 0.04692473559913749, -0.5357615056229168, 0.32481910584351],
  [2, 4.050790541211627, -0.8789272950741327, 0.183059444103578],
  [27, 1.0, -0.8621175737004464, 0.1799795968076621],
  [17, 4.110873864173311, 0.1520139533605345, -0.9378308145686308],
  [22, -0.1772209689547749, -0.9340457680887414, 0.14463912589394934],
  [2, 4.050790541211627, -0.8574572268555605, 0.15215274665930734],
  [16, 15.5, -0.35991822127854106, 0.39486596665598267],
  [22, 0.20570952721642954, -0.36574646199333916, 0.37618222201648127],
  [27, 1.0, -0.8341638484797442, 0.14717665025052445],
  [17, 4.110873864173311, 0.1263971586887813, -0.9217946112721722],
  [19, -1.60873795187622, -0.2788123015971606, 0.4804543445563948],
  [24, 0.16, -0.3298793530577523, 0.3723337893301106],
  [22, -0.1772209689547749, -0.9102820526556737, 0.11985877860406345],
  [19, -3.210709783143492, -0.831471337412837, 0.13069398153523887],
  [14, 0.04692473559913749, -0.4687832784632037, 0.2432081594804523],
  [17, 4.110873864173311, 0.1117297455307911, -0.9083293206985832],
  [22, -0.1772209689547749, -0.8934639354570367, 0.10132734986635812],
  [27, 1.0, -0.7949250002607797, 0.11266450260509396],
  [2, 4.050790541211627, -0.8076498577710514, 0.1121361688959835],
  [16, 15.5, -0.3176302896332043, 0.3166766367756701],
  [10, 1.1775084850328483, 0.2493535662597857, -0.3842679727069415],
  [20, -0.6131010749428227, -0.41449242739950287, 0.24239713953489767],
  [17, 4.110873864173311, 0.09298369146853086, -0.885581488146269],
  [19, -1.60873795187622, -0.2416013096895356, 0.37601708123657657],
  [25, 0.7142857142857143, -0.07955485624629137, 1.3427991777201178],
  [10, 1.1775084850328483, 0.2416955681796047, -0.36435225752824435],
  [20, -0.6131010749428227, -0.38498769250467246, 0.22194836995361605],
  [22, -0.1772209689547749, -0.8683908318005162, 0.0917920360692591],
  [19, -3.210709783143492, -0.7731111073634335, 0.09993479061296125],
  [14, 0.07763221737020863, -0.19062763675535407, 0.4377657873680081],
  [24, 0.16, -0.27729174901948395, 0.28447028198268],
  [17, 4.110873864173311, 0.08371851224561067, -0.8619602492782227],
  [16, 15.5, -0.27626185260730923, 0.26436303885000245],
  [22, -0.1772209689547749, -0.8484334596703985, 0.07866461485326992],
  [27, 1.0, -0.7404685125782395, 0.08928915141480807],
  [10, 1.1775084850328483, 0.21275455409631702, -0.34159759196368417],
  [25, 0.7142857142857143, -0.07371220699844641, 1.1357894867315261],
];

// ---- Small numeric helpers ----

function sigmoid(z: number): number {
  const c = Math.max(-30, Math.min(30, z));
  return 1 / (1 + Math.exp(-c));
}

function average(xs: number[]): number {
  let s = 0;
  for (const x of xs) s += x;
  return xs.length === 0 ? 0 : s / xs.length;
}

function spread(xs: number[]): number {
  const m = average(xs);
  let s = 0;
  for (const x of xs) s += (x - m) * (x - m);
  return xs.length === 0 ? 0 : Math.sqrt(s / xs.length);
}

// Least-squares line through (0, y0), (1, y1), ... : returns [slope, intercept].
function straightLine(ys: number[]): [number, number] {
  const n = ys.length;
  let xm = 0;
  let ym = 0;
  for (let i = 0; i < n; i++) {
    xm += i;
    ym += ys[i];
  }
  xm /= n;
  ym /= n;
  let sxx = 0;
  let sxy = 0;
  for (let i = 0; i < n; i++) {
    sxx += (i - xm) * (i - xm);
    sxy += (i - xm) * (ys[i] - ym);
  }
  const slope = sxx === 0 ? 0 : sxy / sxx;
  return [slope, ym - slope * xm];
}

function dot(weights: number[], values: number[]): number {
  let s = 0;
  for (let i = 0; i < weights.length; i++) s += weights[i] * values[i];
  return s;
}

function standardise(
  feats: number[],
  mean: number[],
  scale: number[],
): number[] {
  return feats.map((v, i) => (v - mean[i]) / scale[i]);
}

// Rank position of each entry when sorted best-first (0 is best).
// Node's sort is stable, so equal scores keep their input order.
function rankPositions(scores: number[]): number[] {
  const order = scores.map((_, i) => i);
  order.sort((a, b) => scores[b] - scores[a]);
  const ranks = new Array<number>(scores.length);
  order.forEach((orig, pos) => {
    ranks[orig] = pos;
  });
  return ranks;
}

interface Game {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
}

// Pad a short history on the left with zeros (days before release)
// or trim a long one to the most recent 14 days.
function fourteenDays(raw: number[]): number[] {
  const vals = raw.map((v) => Number(v) || 0);
  if (vals.length >= 14) return vals.slice(vals.length - 14);
  const pad = new Array<number>(14 - vals.length).fill(0);
  return pad.concat(vals);
}

// The 30 numbers describing one game. `drift` and `growShare` are
// snapshot-level (the established games' drift and growing share).
function describeGame(g: Game, drift: number, growShare: number): number[] {
  const d = fourteenDays(g.daily_visits);
  const firstWeek = d.slice(0, 7);
  const lastWeek = d.slice(7);
  const v = g.visits;
  const fav = g.favorites;
  const meanWeek = average(lastWeek);
  const meanAll = average(d);
  const last = d[13];
  const prev = d[12];
  const [slopeWeek, interceptWeek] = straightLine(lastWeek);
  const [slopeAll] = straightLine(d);
  const [slopeFirst] = straightLine(firstWeek);
  const safeWeek = meanWeek > 0 ? meanWeek : 1;
  const safeAll = meanAll > 0 ? meanAll : 1;
  // How well a straight line fits the last week.
  let ssRes = 0;
  let ssTot = 0;
  for (let i = 0; i < 7; i++) {
    const fit = interceptWeek + slopeWeek * i;
    ssRes += (lastWeek[i] - fit) * (lastWeek[i] - fit);
    ssTot += (lastWeek[i] - meanWeek) * (lastWeek[i] - meanWeek);
  }
  const r2 = ssTot > 0 ? 1 - ssRes / ssTot : 0;
  // Effective growth rate, clipped, and the damped 30-day projection.
  const growth = Math.max(-0.2, Math.min(0.5, slopeWeek / safeWeek));
  let projected = v;
  for (let t = 1; t <= 30; t++) {
    projected += meanWeek * Math.pow(1 + growth, t) * Math.pow(0.97, t);
  }
  const flatTotal = v + 30 * meanWeek;
  const total = d.reduce((a, b) => a + b, 0);
  const biggest = Math.max(...d);
  const zeros = lastWeek.filter((x) => x === 0).length;
  return [
    Math.log1p(v),
    Math.log1p(meanWeek),
    Math.log1p(meanAll),
    slopeWeek / safeWeek,
    slopeAll / safeAll,
    r2,
    (slopeWeek - slopeFirst) / safeWeek,
    Math.log((lastWeek.reduce((a, b) => a + b, 0) + 1) / (firstWeek.reduce((a, b) => a + b, 0) + 1)),
    Math.log((d.slice(11).reduce((a, b) => a + b, 0) + 1) / (d.slice(8, 11).reduce((a, b) => a + b, 0) + 1)),
    spread(lastWeek) / safeWeek,
    spread(d) / safeAll,
    biggest / (total + 1),
    biggest / (total - biggest + 1),
    last / safeWeek,
    fav / Math.max(v, 1),
    Math.log1p(fav / (meanAll + 1)),
    g.avg_session_min,
    Math.log(g.days_since_release),
    Math.min(g.days_since_release, 14) / 14,
    Math.log((flatTotal + 1) / BREAKOUT_TARGET),
    Math.log((projected + 1) / BREAKOUT_TARGET),
    growth,
    drift,
    growShare,
    (last - prev) / safeWeek,
    zeros / 7,
    biggest / safeAll,
    last / safeAll,
    v / ELIGIBLE_MAX,
    lastWeek.reduce((a, b) => a + b, 0) / (total + 1),
  ];
}

function main(): void {
  const args = process.argv.slice(2);
  let inPath: string;
  let outPath: string;
  if (args.length >= 2) {
    inPath = args[0];
    outPath = args[1];
  } else {
    const names = readdirSync("/input").filter((n) => n.endsWith(".in"));
    if (names.length === 0) throw new Error("no .in file in /input");
    const caseId = names[0].slice(0, -3);
    inPath = join("/input", names[0]);
    outPath = join("/output", `${caseId}.out`);
  }
  const snap = JSON.parse(readFileSync(inPath, "utf8")) as {
    games: Game[];
  };
  const games = snap.games;

  // Snapshot-level platform signals, from the established games only.
  const established = games.filter((g) => g.visits >= ELIGIBLE_MAX);
  let drift = 0;
  let growShare = 0;
  if (established.length > 0) {
    const firstTotal = established.reduce((s, g) => s + (g.daily_visits[0] ?? 0), 0);
    const lastTotal = established.reduce(
      (s, g) => s + (g.daily_visits[g.daily_visits.length - 1] ?? 0),
      0,
    );
    drift = lastTotal / Math.max(1, firstTotal) - 1;
    let growing = 0;
    for (const g of established) {
      const [s] = straightLine(fourteenDays(g.daily_visits).slice(7));
      if (s > 0) growing++;
    }
    growShare = growing / established.length;
  }

  const eligible = games.filter((g) => g.visits < ELIGIBLE_MAX);
  if (eligible.length === 0 || drift < DRIFT_EMPTY) {
    mkdirSync("/output", { recursive: true });
    writeFileSync(outPath, JSON.stringify({ ranked: [] }) + "\n");
    return;
  }

  const feats = eligible.map((g) => describeGame(g, drift, growShare));
  const linearScore = feats.map(
    (f) => dot(LINEAR_WEIGHTS, standardise(f.slice(0, 19), LINEAR_MEAN, LINEAR_SCALE)) + LINEAR_BIAS,
  );
  const logitProb = feats.map((f) => {
    const z = dot(LOGIT_WEIGHTS, standardise(f, LOGIT_MEAN, LOGIT_SCALE)) + LOGIT_BIAS;
    return sigmoid(z);
  });
  const boostProb = feats.map((f) => {
    let total = BOOST_BASE;
    for (const [idx, cut, low, high] of STUMPS) {
      total += BOOST_RATE * (f[idx] <= cut + TIE_EPS ? low : high);
    }
    return sigmoid(total);
  });

  const rankLinear = rankPositions(linearScore);
  const rankLogit = rankPositions(logitProb);
  const rankBoost = rankPositions(boostProb);
  const order = eligible.map((_, i) => i);
  order.sort((a, b) => {
    const ra = (rankLinear[a] + rankLogit[a] + rankBoost[a]) / 3;
    const rb = (rankLinear[b] + rankLogit[b] + rankBoost[b]) / 3;
    return ra - rb;
  });

  let expected = 0;
  for (let i = 0; i < eligible.length; i++) expected += (logitProb[i] + boostProb[i]) / 2;
  const take = Math.max(1, Math.min(10, Math.round(expected)));
  const ranked = order.slice(0, take).map((i) => eligible[i].id);

  mkdirSync("/output", { recursive: true });
  writeFileSync(outPath, JSON.stringify({ ranked }) + "\n");
}

main();

// Revision note (second writing pass): the logistic regressions use
// L2 = 5 rather than the first guess of 20, because on the practice
// weeks the lighter penalty lifts the viral weeks (p07 crosses the
// 0.4 bar, p09 gains) without moving the quiet or empty weeks. The
// empty-week cut at -0.12 sits in the middle of a wide gap: the three
// no-breakout practice weeks sit near -0.18, the weakest breakout
// week near -0.07.
