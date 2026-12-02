// Builds report/rl_home_battery_report.pptx from the figures in docs/img and the numbers in results/.
// Usage (from the repository root):  cd report && npm install && node build_deck.js
// Every number on the slides comes from results/*.csv (see README.md); nothing is computed here.
"use strict";
const path = require("path");
const pptxgen = require("pptxgenjs");

const ROOT = path.join(__dirname, "..");
const IMG = (name) => path.join(ROOT, "docs", "img", name);
const OUT = path.join(__dirname, "rl_home_battery_report.pptx");
const REPO = "https://github.com/lechi-lilov/rl-home-battery";

// ---- palette (hex, no '#') -------------------------------------------------------------------------------
const NAVY = "14213D", INK = "1F2937", MUTED = "5B6472", TINT = "EEF3FA", LINE = "C9D3E0", WHITE = "FFFFFF";
const ICE = "CADCFC";
// agent colours = the colours used in every figure (scripts/make_figures.py)
const BLUE = "2A78D6", ORANGE = "EB6834", AQUA = "1BAF7A", AMBER = "EDA100";
const HILITE = "DCEBFB";   // light blue row highlight (residual SAC)

const W = 13.333, M = 0.6, CW = W - 2 * M;   // LAYOUT_WIDE, margins, content width
const TOP = 1.4, BOTTOM = 6.85;               // content area under the title, above the footer

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";
pres.author = "Lilov Lechi";
pres.title = "Home Battery Energy Management with Reinforcement Learning";
pres.subject = "Reinforcement Learning course project report";
pres.theme = { headFontFace: "Cambria", bodyFontFace: "Calibri" };

// ---- layouts ---------------------------------------------------------------------------------------------
const FOOTER = "Home battery energy management with RL  ·  Lilov Lechi (120260317)";
pres.defineSlideMaster({
  title: "TITLE_DARK",
  background: { color: NAVY },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 1.55, w: 11.7, h: 1.9, fontFace: "Cambria",
        fontSize: 40, bold: true, color: WHITE, valign: "bottom", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 3.6, w: 11.7, h: 0.6, fontFace: "Calibri",
        fontSize: 20, color: ICE, valign: "top", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: WHITE },
  margin: [0.5, 0.6, 0.7, 0.6],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 0.35, w: CW, h: 0.85, fontFace: "Cambria",
        fontSize: 30, bold: true, color: NAVY, valign: "middle", align: "left", margin: 0 }, text: "" } },
    { text: { text: FOOTER, options: { x: M, y: 7.0, w: 9, h: 0.3, fontFace: "Calibri", fontSize: 10, color: MUTED,
        margin: 0 } } },
  ],
  slideNumber: { x: 12.13, y: 7.0, w: 0.6, h: 0.3, fontFace: "Calibri", fontSize: 10, color: MUTED, align: "right" },
});
pres.defineSlideMaster({
  title: "DARK",
  background: { color: NAVY },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 0.35, w: CW, h: 0.85, fontFace: "Cambria",
        fontSize: 32, bold: true, color: WHITE, valign: "middle", align: "left", margin: 0 }, text: "" } },
  ],
  slideNumber: { x: 12.13, y: 7.0, w: 0.6, h: 0.3, fontFace: "Calibri", fontSize: 10, color: ICE, align: "right" },
});

// ---- helpers ---------------------------------------------------------------------------------------------
let section = null;
function addSlide(title, notes, master = "CONTENT") {
  const s = pres.addSlide({ masterName: master, sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  if (notes) s.addNotes(notes);
  return s;
}
function newSection(title) { section = title; pres.addSection({ title }); }

// Picture fitted into a box (keeps the aspect ratio, centred horizontally, top-aligned).
function picture(s, file, aspect, box, alt, vcenter = false) {
  let w = box.w, h = w / aspect;
  if (h > box.h) { h = box.h; w = h * aspect; }
  const x = box.x + (box.w - w) / 2, y = vcenter ? box.y + (box.h - h) / 2 : box.y;
  s.addImage({ path: IMG(file), x, y, w, h, altText: alt });
  return { x, y, w, h };
}
// Bulleted list. An item is a string or [bold label, rest].
function bullets(s, items, box, size = 16, color = INK) {
  const runs = [];
  items.forEach((it, i) => {
    const last = i === items.length - 1;
    const para = { bullet: { indent: 18 }, paraSpaceAfter: 8, color };
    if (Array.isArray(it)) {
      // paragraph options only on the first run: a run carrying `bullet` would start a new paragraph
      runs.push({ text: it[0] + " ", options: { ...para, bold: true } });
      runs.push({ text: it[1], options: { color, breakLine: !last } });
    } else {
      runs.push({ text: it, options: { ...para, breakLine: !last } });
    }
  });
  s.addText(nb(runs), { x: box.x, y: box.y, w: box.w, h: box.h, fontSize: size, valign: "top", margin: 0,
    isTextBox: true, objectName: box.name || "bullets" });
}
function card(s, x, y, w, h, fill = TINT, name = "card") {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: fill },
    line: { color: fill }, objectName: name });
}
// Keep a number and its unit on one line ("5.7 kWh", "90 %"): replace the space by a no-break space.
function nb(t) {
  if (Array.isArray(t)) return t.map((r) => ({ ...r, text: nb(r.text) }));
  return String(t).replace(/(\d) (%|pp|kWh|kW|won|h|k)(?=[\s,.;:)/]|$)/g, "$1 $2");
}
function text(s, t, box, opts = {}) {
  s.addText(nb(t), { x: box.x, y: box.y, w: box.w, h: box.h, fontSize: 16, color: INK, valign: "top", margin: 0,
    isTextBox: true, ...opts });
}
// Big number + label inside a tinted card.
function stat(s, x, y, w, h, big, label, color = BLUE, size = 36) {
  card(s, x, y, w, h, TINT, "stat card");
  text(s, big, { x: x + 0.25, y: y + 0.15, w: w - 0.5, h: h * 0.5 }, { fontSize: size, bold: true, color,
    fontFace: "Cambria", valign: "middle" });
  text(s, label, { x: x + 0.25, y: y + 0.15 + h * 0.5, w: w - 0.5, h: h * 0.5 - 0.3 }, { fontSize: 14, color: INK });
}
// Caption under a picture (pass the box returned by picture()) or across the content width.
function caption(s, t, y, h = 0.5, under = null) {
  const x = under ? under.x : M, w = under ? under.w : CW;
  text(s, t, { x, y, w, h }, { fontSize: 12, color: MUTED, italic: true });
}
// Table with a navy header row; rows = arrays of strings; highlight = row indices (0-based, without header).
function table(s, header, rows, box, colW, size = 14, highlight = []) {
  const head = header.map((h) => ({ text: h, options: { bold: true, color: WHITE, fill: { color: NAVY } } }));
  const body = rows.map((r, i) => r.map((c, j) => ({ text: nb(c), options: {
    bold: highlight.includes(i) || j === 0, color: INK,
    fill: { color: highlight.includes(i) ? HILITE : (i % 2 ? "F7F9FC" : WHITE) } } })));
  s.addTable([head, ...body], { x: box.x, y: box.y, w: box.w, colW, fontFace: "Calibri", fontSize: size,
    border: { type: "solid", pt: 0.75, color: LINE }, valign: "middle", margin: [4, 6, 4, 6] });
}

// =========================================================================================================
// 1. Title (student ID, name, GitHub link: required on the first slide)
section = null;
newSection("Title");
{
  const s = addSlide("Home Battery Energy Management with Reinforcement Learning",
    "Course project report. Student ID 120260317, Lilov Lechi. Code, models and README: " + REPO, "TITLE_DARK");
  s.addText("Reinforcement Learning course project  ·  final report", { placeholder: "body" });
  const rows = [["Student ID", "120260317"], ["Name", "Lilov Lechi"], ["GitHub", "github.com/lechi-lilov/rl-home-battery"],
    ["Team", "1 member (solo project)"]];
  rows.forEach(([k, v], i) => {
    const y = 4.75 + i * 0.5;
    text(s, k, { x: 0.8, y, w: 1.8, h: 0.4 }, { fontSize: 18, color: ICE });
    const opts = { fontSize: 18, bold: true, color: WHITE };
    if (k === "GitHub") opts.hyperlink = { url: REPO, tooltip: "Project repository" };
    text(s, v, { x: 2.6, y, w: 8, h: 0.4 }, opts);
  });
  s.addShape(pres.shapes.OVAL, { x: 11.2, y: 4.7, w: 1.3, h: 1.3, fill: { color: AMBER }, line: { color: AMBER },
    objectName: "sun motif" });
}

// =========================================================================================================
newSection("1 Topic and goal");
{
  const s = addSlide("The goal: a smaller bill for a home with solar and a battery",
    "Problem and optimisation objective. The headline results on the right are from the single test-year evaluation.");
  bullets(s, [
    ["Setting:", "a household with rooftop PV and a 10 kWh battery, billed by KEPCO's time-of-use tariff"],
    ["Decision:", "every hour the agent chooses how much to charge or discharge (−5 … +5 kW)"],
    ["Objective:", "minimise the yearly energy cost = Σ grid import × hourly price (exported energy earns nothing)"],
    ["Question:", "can RL learn a better schedule than simple rules and a forecasting MPC, using only past data?"],
  ], { x: M, y: TOP + 0.3, w: 6.9, h: 5.0 }, 20);
  const x = 8.0, w = W - M - x;
  stat(s, x, TOP + 0.1, w, 1.6, "17.7 %", "bill saving on the 10 training homes (test year)");
  stat(s, x, TOP + 1.95, w, 1.6, "14.3 %", "bill saving on 24 homes never seen in training");
  stat(s, x, TOP + 3.8, w, 1.6, "68 % / 64 %", "of the perfect-foresight saving captured (training / unseen homes)");
}

// =========================================================================================================
newSection("2 Environment and dataset");
{
  const s = addSlide("Data: real homes from Ausgrid, Korean time-of-use prices",
    "Dataset and preprocessing. The selection rule was fixed before looking at any result.");
  bullets(s, [
    ["Source:", "Ausgrid Solar Home Electricity Data, 300 homes with PV, half-hourly, Jul 2010 – Jun 2013 (CC BY 3.0 AU)"],
    ["Selection:", "complete data and daily load in the 25–75th percentile → 147 candidates; random draw (seeds 42, 43): 10 training + 24 held-out homes"],
    ["Preprocessing:", "half-hours summed to hours; load = general + controlled load, PV = gross generation; each file's date format parsed explicitly (fails loudly)"],
    ["Price:", "KEPCO residential TOU tariff, Jeju, effective 2023-05-16 (energy charges only)"],
  ], { x: M, y: TOP + 0.1, w: 6.3, h: 5.3 }, 17);
  const r = picture(s, "data_profile.png", 1.957, { x: 7.2, y: TOP + 0.1, w: W - M - 7.2, h: 4.8 },
    "Average daily profile of household load and PV generation", true);
  caption(s, "Average daily load and PV of the selected homes.", r.y + r.h + 0.1, 0.5, r);
}
{
  const s = addSlide("Time split: the test year comes after everything else",
    "Split by time; validation weeks are spread over all seasons. The test year is used once.");
  table(s, ["Split", "Days", "Used for"], [
    ["Train", "Jul 2010 – Jun 2012, except days 8–14 of each month (563 days)", "learning"],
    ["Validation", "days 8–14 of every month, Jul 2010 – Jun 2012 (24 weeks, all seasons)", "hyper-parameters, checkpoints, tuning the rule and MPC"],
    ["Test", "Jul 2012 – Jun 2013 (one full year)", "final numbers only, evaluated once"],
  ], { x: M, y: TOP + 0.1, w: CW }, [1.8, 6.2, 4.1], 16);
  const y = 4.0, w = (CW - 2 * 0.3) / 3, h = 2.6;
  [["No leakage", "Training episodes stay inside one block of training days and start ≥ 24 h after it begins, so neither the episode nor its 24 h look-back touches a validation day (tested)."],
   ["Never-seen homes", "The 24 held-out homes are used in no training run and in no choice; they measure generalisation to new households."],
   ["All seasons in validation", "One week per month, so hyper-parameters are not tuned to a single season."],
  ].forEach(([h1, body], i) => {
    const x = M + i * (w + 0.3);
    card(s, x, y, w, h);
    text(s, h1, { x: x + 0.25, y: y + 0.2, w: w - 0.5, h: 0.45 }, { fontSize: 18, bold: true, color: NAVY });
    text(s, body, { x: x + 0.25, y: y + 0.75, w: w - 0.5, h: h - 0.95 }, { fontSize: 15 });
  });
}
{
  const s = addSlide("Tariff and battery model",
    "Prices from configs/tariff_jeju.yaml, battery from configs/env.yaml (assumed typical values).");
  const r = picture(s, "tariff.png", 2.021, { x: M, y: TOP + 0.05, w: 6.9, h: 3.6 }, "KEPCO residential TOU tariff by hour and season");
  bullets(s, [
    "Light 22–08 h, mid 08–16 h, peak 16–22 h, same bands all year",
    "Peak / light price ratio 1.37 (spring, autumn) to 1.59 (summer, winter)",
    "Basic charge ignored: it does not depend on battery use",
  ], { x: M, y: r.y + r.h + 0.25, w: 6.9, h: 1.6 }, 15);
  const gx = 7.9, cw = (W - M - gx - 0.3) / 2, ch = 1.55;
  [["10 kWh", "battery capacity"], ["5 kW", "max charge / discharge"], ["95 %", "one-way efficiency (90 % round trip)"],
   ["10 – 90 %", "usable state of charge"], ["0 won", "price for exported energy"], ["No export", "zero-export inverter: discharge ≤ current net load (v2)"],
  ].forEach(([big, label], i) => {
    const x = gx + (i % 2) * (cw + 0.3), y = TOP + 0.05 + Math.floor(i / 2) * (ch + 0.25);
    card(s, x, y, cw, ch);
    text(s, big, { x: x + 0.2, y: y + 0.15, w: cw - 0.4, h: 0.6 }, { fontSize: 24, bold: true, color: i === 5 ? ORANGE : BLUE, fontFace: "Cambria", fit: "none" });
    text(s, label, { x: x + 0.2, y: y + 0.8, w: cw - 0.4, h: 0.65 }, { fontSize: 14 });
  });
}

// =========================================================================================================
newSection("3 State, action, reward");
{
  const s = addSlide("MDP design: state, action, reward",
    "Each choice with its justification. The information restriction (no current-hour load or PV) is checked by a test.");
  table(s, ["", "Design", "Why"], [
    ["State (14)", "hour and day-of-year as sin/cos, weekend flag, battery charge, price now and next 5 h, previous hour's load and PV",
      "the tariff is a public schedule, so price look-ahead is legitimate; the current hour's load and PV are not known when deciding (tested)"],
    ["Action", "battery power in [−1, 1] × 5 kW; SAC continuous, DQN and MaskablePPO 11 levels (1 kW steps)",
      "5 levels (2.5 kW) were too coarse for ~1 kW household loads; impossible requests are clipped by the battery limits"],
    ["Reward", "money saved this hour vs. the same home without a battery, ÷ 100, plus potential-based shaping",
      "removes the large uncontrollable bill from the signal (next slide)"],
    ["Episode", "training: 7 days, random home, start day and charge; evaluation: every validation week / the whole test year, start at 50 %",
      "random starts give diverse experience; evaluation episodes are fixed and identical for all methods"],
  ], { x: M, y: TOP + 0.05, w: CW }, [1.6, 5.3, 5.2], 16);
  caption(s, "Residual SAC additionally observes the rule's proposed action (15 numbers).", 6.4, 0.4);
}
{
  const s = addSlide("Reward: money saved, plus the value of stored energy",
    "Reward design and the two reward variants that failed in pilots.");
  card(s, M, TOP + 0.05, 6.8, 1.55, TINT, "formula");
  text(s, [
    { text: "r", options: { italic: true } }, { text: "t", options: { subscript: true, italic: true } },
    { text: " = (cost without battery − cost with battery) / 100 + Φ(s′) − Φ(s)", options: { breakLine: true } },
    { text: "Φ(s) = 154.7 won/kWh × stored energy", options: { breakLine: true } },
    { text: "154.7 = average tariff price × discharge efficiency", options: { fontSize: 14, color: MUTED } },
  ], { x: M + 0.25, y: TOP + 0.15, w: 6.3, h: 1.35 }, { fontSize: 16, color: NAVY, valign: "middle" });
  bullets(s, [
    ["Savings, not −cost:", "the uncontrollable bill is removed → much lower variance"],
    ["Shaping (Ng et al., 1999):", "stored energy is paid when it is stored, not days later when it is used"],
    ["Shaping γ = 1:", "an episode's rewards add up exactly to the money saved (tested); the end credit stops \"empty the battery at the end\""],
    ["Failed pilots:", "−cost reward (signal buried in the bill); shaping with γ < 1 charged (1 − γ)Φ per hour → agents emptied the battery at a loss"],
  ], { x: M, y: TOP + 1.9, w: 6.8, h: 3.6 }, 15);
  const r = picture(s, "loop.png", 2.167, { x: 7.65, y: TOP + 0.05, w: W - M - 7.65, h: 4.6 }, "Agent-environment loop", true);
  caption(s, "One step = one hour. The agent sees only the past; the environment applies the battery physics.", r.y + r.h + 0.15, 0.7, r);
}

// =========================================================================================================
newSection("4 RL algorithms, hyper-parameters and implementation");
{
  const s = addSlide("Four RL algorithms, chosen by action type",
    "Why each algorithm is in the comparison. Colours match every results figure.");
  const cards = [
    ["Residual SAC", BLUE, "continuous residual r; action = clip(rule + r)",
      "starts as the tuned rule (last actor layer = 0) and learns only what the rule gets wrong (Silver et al., 2018); buffer warmed up with 20 k rule transitions"],
    ["SAC", ORANGE, "continuous power", "off-policy, sample-efficient, maximum-entropy exploration (Haarnoja et al., 2018)"],
    ["DQN", AQUA, "11 power levels", "value-based reference on the discretised action (Mnih et al., 2015)"],
    ["MaskablePPO", AMBER, "11 levels, invalid ones masked", "on-policy reference; plain Gaussian PPO got stuck at the action bound; categorical levels + masking fix it (Tang & Agrawal, 2020; Huang & Ontañón, 2022)"],
  ];
  const w = (CW - 3 * 0.3) / 4, y = TOP + 0.05, h = 4.4;
  cards.forEach(([name, col, act, why], i) => {
    const x = M + i * (w + 0.3);
    card(s, x, y, w, h);
    s.addShape(pres.shapes.OVAL, { x: x + 0.25, y: y + 0.3, w: 0.32, h: 0.32, fill: { color: col }, line: { color: col },
      objectName: "agent colour" });
    text(s, name, { x: x + 0.7, y: y + 0.22, w: w - 0.9, h: 0.5 }, { fontSize: 20, bold: true, color: NAVY });
    text(s, act, { x: x + 0.25, y: y + 0.9, w: w - 0.5, h: 0.75 }, { fontSize: 16, italic: true, color: MUTED });
    text(s, why, { x: x + 0.25, y: y + 1.75, w: w - 0.5, h: h - 1.95 }, { fontSize: 16 });
  });
  text(s, "All: Stable-Baselines3 / sb3-contrib, network 2 × 64, 500 000 environment steps (≈ 57 years of hourly data).",
    { x: M, y: 6.05, w: CW, h: 0.5 }, { fontSize: 16, bold: true, color: NAVY });
}
{
  const s = addSlide("Baselines: from no battery to perfect foresight",
    "Three baselines use exactly the agent's information; the reactive one has more; the LP oracle knows the future.");
  table(s, ["Policy", "Idea", "Knows"], [
    ["Do nothing", "battery never used", "–"],
    ["Self-consumption (causal)", "charge with the previous hour's PV surplus, discharge to cover its deficit", "past hours (= agent)"],
    ["Rule-based (tuned)", "charge in the cheapest hours to a target, discharge in the most expensive, self-consumption between; 4 parameters tuned on validation", "past + tariff (= agent)"],
    ["MPC", "every midnight: 48 h forecast (mean of the same hour over the last 7 days), solve the oracle's LP, apply 24 h; tuned on validation", "past + tariff (= agent)"],
    ["Self-consumption (reactive)", "as causal, but with the current hour's load and PV, like a real-time inverter", "+ current hour (advantage)"],
    ["LP oracle", "linear program over the whole episode with the exact physics: a lower bound on cost", "the whole future"],
  ], { x: M, y: TOP + 0.05, w: CW }, [2.9, 6.5, 2.7], 16, [5]);
  caption(s, "The oracle's plan replayed in the environment reproduces the LP cost (tested): environment and optimiser agree on the physics.", 6.35, 0.4);
}
{
  const s = addSlide("Hyper-parameters: fixed for fairness, tuned on validation",
    "Fixed values from configs/algos.yaml; tuning protocol with the edge-extension rule.");
  table(s, ["", "SAC / residual SAC", "DQN", "MaskablePPO"], [
    ["Data", "200 k buffer, batch 256, τ 0.005, 1 update / step", "200 k buffer, batch 64, target update 2000, train every 4", "n_steps 2048, batch 64, 10 epochs"],
    ["Warm-up, other", "5 k random steps (SAC); 20 k rule steps (residual)", "5 k random steps; ε 1 → 0.05 over 20 %", "GAE λ 0.95, clip 0.2"],
    ["Shared", "network 2 × 64, 500 k steps", "network 2 × 64, 500 k steps", "network 2 × 64, 500 k steps"],
  ], { x: M, y: TOP + 0.05, w: CW }, [1.7, 3.6, 3.6, 3.2], 14);
  text(s, "Tuning protocol", { x: M, y: 3.95, w: CW, h: 0.45 }, { fontSize: 20, bold: true, color: NAVY });
  bullets(s, [
    ["Grid:", "learning rate {1e-4, 3e-4, 1e-3, 3e-3} × γ {0.97, 0.99}, 2 seeds each, best validation checkpoint per run"],
    ["Edge rule (Google Tuning Playbook):", "a best point on the grid edge is extended — lr 3e-3 for all; γ 0.995 (SAC, residual SAC, DQN), 0.95 (MaskablePPO); last step γ 0.998 for SAC, fixed before its result"],
    ["Selection:", "highest mean validation saving; 74 tuning runs in total"],
  ], { x: M, y: 4.45, w: CW, h: 2.4 }, 15);
}
{
  const s = addSlide("Tuning result: every selected setting is an interior optimum",
    "Different hyper-parameters compared (validation, mean of 2 tuning seeds).");
  const r = picture(s, "hyperparameters.png", 2.357, { x: M, y: TOP + 0.05, w: 7.6, h: 3.4 }, "Validation saving for each learning rate and gamma");
  table(s, ["Selected", "lr", "γ", "Val. saving"], [
    ["Residual SAC", "1e-3", "0.99", "16.99 %"], ["SAC", "1e-3", "0.995", "14.50 %"],
    ["DQN", "1e-3", "0.99", "14.35 %"], ["MaskablePPO", "1e-3", "0.97", "13.26 %"],
  ], { x: 8.55, y: TOP + 0.05, w: W - M - 8.55 }, [1.75, 0.65, 0.75, 1.03], 14, [0]);
  bullets(s, [
    "Every selected setting beats all of its tried neighbours → no optimum on the edge of the searched space",
    "DQN is flat in γ (0.97 – 0.995 within 0.1 pp); SAC becomes unstable at γ 0.998 (seeds 12.6 vs 14.5 %), as expected when γ → 1 (François-Lavet et al., 2015)",
    "lr 1e-3 was best for all four algorithms once 3e-3 had been tried",
  ], { x: M, y: r.y + r.h + 0.3, w: CW, h: 1.9 }, 15);
}
{
  const s = addSlide("Implementation: own environment and pipeline",
    "How the project is implemented: which parts were written for this project and which come from libraries.");
  table(s, ["Component", "Code", "How it is implemented"], [
    ["Data and splits", "scripts/01_preprocess.py, env/data.py", "half-hours → hours; time-based train / validation / test segments per home"],
    ["Environment", "env/energy_env.py, env/wrappers.py", "Gymnasium API (passes check_env): battery physics, zero-export inverter, savings reward with shaping; 11-level wrapper and action mask"],
    ["Baselines", "baselines/", "self-consumption, rule (grid search on validation), MPC and LP oracle as linear programs (SciPy HiGHS)"],
    ["RL training", "agents/train.py", "SAC and DQN (Stable-Baselines3), MaskablePPO (sb3-contrib); validation every 50 k steps, best checkpoint kept"],
    ["Residual RL", "agents/residual.py", "residual wrapper, zero-initialised actor output, rule warm-up of the replay buffer"],
    ["Experiments", "experiments/, scripts/", "sweep → select → final seeds; one test evaluation; t and bootstrap CIs, paired tests; figures"],
  ], { x: M, y: TOP + 0.05, w: CW }, [2.0, 3.6, 6.5], 14);
  const y = 5.5, w = (CW - 0.3) / 2, h = 1.3;
  card(s, M, y, w, h);
  text(s, [{ text: "Written for this project: ", options: { bold: true, color: NAVY } },
    { text: "environment, data pipeline, all baselines incl. LP and MPC, residual RL and warm-up, masking, evaluation and statistics, 51 tests" }],
    { x: M + 0.25, y: y + 0.15, w: w - 0.5, h: h - 0.3 }, { fontSize: 14, valign: "middle" });
  card(s, M + w + 0.3, y, w, h);
  text(s, [{ text: "From libraries: ", options: { bold: true, color: NAVY } },
    { text: "RL algorithms (Stable-Baselines3, sb3-contrib, PyTorch), Gymnasium API, LP solver (SciPy HiGHS), pandas, matplotlib" }],
    { x: M + w + 0.55, y: y + 0.15, w: w - 0.5, h: h - 0.3 }, { fontSize: 14, valign: "middle" });
}

// =========================================================================================================
newSection("5 Experiment setup and metrics");
{
  const s = addSlide("Experiment setup and evaluation metrics",
    "What was run and how it is measured.");
  const w = (CW - 0.3) / 2, y = TOP + 0.05, h = 5.25;
  [["Setup", [
      ["Test:", "one full unseen year (Jul 2012 – Jun 2013), evaluated once with the final models"],
      ["Homes:", "10 training homes + 24 never-seen homes"],
      ["Final models:", "the selected setting retrained with 5 new seeds (100–104) → 20 models"],
      ["Policies:", "deterministic actions at evaluation; baselines are deterministic"],
    ]],
   ["Metrics", [
      ["Saving %:", "1 − yearly cost / cost of the same home without a battery"],
      ["Share of oracle:", "saving / LP oracle saving, per home"],
      ["Seeds:", "mean of 5 seeds ± 95 % Student-t CI (percentile bootstrap in the CSV)"],
      ["Paired tests:", "per-home difference to each baseline, 95 % CI over homes, number of homes where the agent is better"],
      ["Learning curves:", "validation saving every 50 k steps"],
    ]]].forEach(([head, items], i) => {
    const x = M + i * (w + 0.3);
    card(s, x, y, w, h);
    text(s, head, { x: x + 0.3, y: y + 0.2, w: w - 0.6, h: 0.5 }, { fontSize: 20, bold: true, color: NAVY });
    bullets(s, items, { x: x + 0.3, y: y + 0.85, w: w - 0.6, h: h - 1.0 }, 18);
  });
}

// =========================================================================================================
newSection("6 Results");
{
  const s = addSlide("Residual SAC saves the most of all controllers except the oracle",
    "Multiple algorithms compared with baselines on the test year; error bars are 95 % CIs over 5 seeds.");
  const r = picture(s, "test_results.png", 2.373, { x: M, y: TOP, w: CW, h: 4.95 }, "Test-year saving of every agent and baseline");
  caption(s, "Test year, saving vs. no battery. Agents: mean of 5 seeds ± 95 % CI. Only the LP oracle, which knows the future, saves more.", r.y + r.h + 0.1);
}
{
  const s = addSlide("Test year in numbers",
    "Raw values: results/agents_summary.csv and results/baselines_summary.csv.");
  table(s, ["Controller", "10 training homes", "24 unseen homes", "Share of oracle saving"], [
    ["LP oracle (perfect foresight)", "26.2 %", "23.0 %", "100 % / 100 %"],
    ["Residual SAC", "17.7 % ± 0.2", "14.3 % ± 0.2", "68 % / 64 %"],
    ["Self-consumption, reactive (sees current hour)", "17.0 %", "14.1 %", "63 % / 52 %"],
    ["DQN", "15.1 % ± 0.5", "12.1 % ± 0.3", "57 % / 53 %"],
    ["SAC", "14.2 % ± 0.7", "12.2 % ± 0.5", "55 % / 58 %"],
    ["MPC (7-day forecast)", "14.2 %", "13.8 %", "54 % / 60 %"],
    ["Rule-based (tuned)", "14.1 %", "12.4 %", "54 % / 54 %"],
    ["MPC (persistence forecast)", "13.6 %", "13.0 %", "52 % / 58 %"],
    ["MaskablePPO", "12.6 % ± 0.6", "11.0 % ± 0.2", "49 % / 53 %"],
    ["Self-consumption, causal", "10.5 %", "9.3 %", "39 % / 33 %"],
  ], { x: M, y: TOP + 0.05, w: CW }, [5.0, 2.3, 2.3, 2.5], 14, [1]);
  caption(s, "Agents: mean of 5 seeds ± 95 % CI. Baselines are deterministic (mean over homes). Share of oracle saving computed per home, then averaged.", 6.4, 0.4);
}
{
  const s = addSlide("Paired tests: residual SAC beats the rule on 32 of 34 homes",
    "Paired per-home differences, agent averaged over its seeds; 95 % CI over homes. Full table: results/agents_vs_baselines.csv.");
  const r = picture(s, "paired_differences.png", 2.645, { x: M, y: TOP, w: CW, h: 4.3 }, "Paired per-home differences between agents and baselines");
  bullets(s, [
    ["vs. rule:", "+3.7 pp [2.1, 5.3], better on 10/10 homes · +1.9 pp [1.3, 2.6], 22/24 unseen homes"],
    ["vs. MPC:", "+3.5 pp [2.4, 4.7] on training homes · +0.5 pp [−1.0, 2.0] on unseen homes (not significant)"],
    ["Plain SAC, DQN, MaskablePPO:", "not significantly different from the rule (95 % t-intervals include 0)"],
  ], { x: M, y: r.y + r.h + 0.15, w: CW, h: 1.3 }, 14);
}
{
  const s = addSlide("Learning curves: residual SAC starts at the rule and improves",
    "Validation saving of the 20 final runs during training.");
  const r = picture(s, "learning_curves.png", 2.323, { x: M, y: TOP, w: CW, h: 4.85 }, "Validation learning curves of the final runs");
  caption(s, "Validation saving of the final runs (5 seeds, mean ± 95 % CI). Residual SAC begins at the rule's level after the warm-up; DQN and SAC climb to about the rule / MPC level; MaskablePPO stays below.", r.y + r.h + 0.1, 0.6);
}
{
  const s = addSlide("What the agent learned on three test days",
    "Interpretability: price, state of charge and actions on three typical test days, chosen by a fixed rule.");
  const r = picture(s, "example_days.png", 1.841, { x: M, y: TOP, w: 8.9, h: 5.35 }, "Three typical test days: price, battery charge and actions of residual SAC, rule and oracle");
  const x = r.x + r.w + 0.35, w = W - M - x;
  bullets(s, [
    "Residual SAC fills the battery with cheap night energy, like the oracle, and spends it through the day and the evening peak",
    "The rule charges one night hour at full power (to ~5.7 kWh) and is empty before the evening peak",
  ], { x, y: TOP + 0.05, w, h: 2.6 }, 15);
  text(s, "Saving over these 3 days", { x, y: 4.15, w, h: 0.4 }, { fontSize: 15, bold: true, color: NAVY });
  [["Oracle", "1,440 won", MUTED], ["Residual SAC", "1,201 won", BLUE], ["Rule", "468 won", INK]].forEach(([k, v, c], i) => {
    const y = 4.6 + i * 0.6;
    card(s, x, y, w, 0.5);
    text(s, k, { x: x + 0.15, y: y + 0.05, w: w * 0.55, h: 0.4 }, { fontSize: 15, valign: "middle" });
    text(s, v, { x: x + w * 0.5, y: y + 0.05, w: w * 0.5 - 0.15, h: 0.4 }, { fontSize: 15, bold: true, color: c, align: "right", valign: "middle" });
  });
}
{
  const s = addSlide("The gap to the oracle is the value of information",
    "Same MPC code with the true future instead of a forecast: this decomposes the gap between MPC and the oracle.");
  picture(s, "value_of_information.png", 2.762, { x: M, y: TOP - 0.05, w: CW, h: 3.75 }, "Decomposition of the gap between MPC and the LP oracle");
  const w = (CW - 2 * 0.3) / 3, y = 5.2, h = 1.6;
  stat(s, M, y, w, h, "+11.9 / +9.1 pp", "value of a perfect load and PV forecast", BLUE, 26);
  stat(s, M + w + 0.3, y, w, h, "0.09 / 0.06 pp", "cost of planning only 48 h ahead", AQUA, 26);
  stat(s, M + 2 * (w + 0.3), y, w, h, "1–10 % vs. 7–23 %", "real vs. perfect forecasts in the literature (Bean & Khan, 2018)", MUTED, 26);
}
{
  const s = addSlide("Generalisation and selection bias",
    "Seen vs. unseen homes, and the winner's curse of hyper-parameter selection.");
  bullets(s, [
    ["Unseen homes:", "saving 17.7 → 14.3 %, but the oracle also drops 26.2 → 23.0 %; both groups use the same test year, so this is a property of the homes. Share of the oracle saving: 68 → 64 %"],
    ["Winner's curse:", "retraining the selected settings on new seeds lowered validation scores (residual SAC 16.99 → 16.74, SAC 14.50 → 14.20, DQN 14.35 → 14.19, MaskablePPO 13.26 → 12.54), as expected (Eimer et al., 2023)"],
    ["Consequence:", "all test numbers come from the 5 new seeds only; the validation ranking did not change"],
  ], { x: M, y: TOP + 0.1, w: 5.9, h: 5.3 }, 17);
  const r = picture(s, "winners_curse.png", 2.289, { x: 6.85, y: TOP + 0.1, w: W - M - 6.85, h: 4.9 }, "Validation score of tuning seeds vs. new seeds", true);
  caption(s, "Validation saving: tuning seeds vs. the 5 new seeds of the final runs.", r.y + r.h + 0.1, 0.5, r);
}

// =========================================================================================================
newSection("7 Discussion and conclusion");
{
  const s = addSlide("What failed, and how it was fixed",
    "Ablations: v1 to v2 environment, residual SAC warm-up, PPO to MaskablePPO.");
  const r = picture(s, "ablations.png", 2.125, { x: M, y: TOP - 0.05, w: CW, h: 4.45 }, "Ablations: environment version, warm-up, action masking");
  const w = (CW - 2 * 0.3) / 3, y = r.y + r.h + 0.15;
  [["(a) v1 → v2", "In v1 the battery could discharge into the grid for nothing; agents kept it full (SAC stored 0 kWh of PV) and all lost to the rules. A zero-export inverter (real hardware behaviour) fixed it: 12.6–15.1 %."],
   ["(b) Residual SAC warm-up", "With SB3's random warm-up, 11 of 12 runs (lr ≤ 1e-3) stayed at the rule. 20 k rule transitions in the buffer: every setting learned (e.g. 13.4 → 16.8 %)."],
   ["(c) PPO → MaskablePPO", "Gaussian PPO got stuck at the action bound (0.2 %). Categorical actions + invalid-action masking: 2.4 % (v1)."],
  ].forEach(([h1, body], i) => {
    const x = M + i * (w + 0.3);
    text(s, [{ text: h1 + "  ", options: { bold: true, color: NAVY } }, { text: body }], { x, y, w, h: BOTTOM - y + 0.05 }, { fontSize: 12 });
  });
}
{
  const s = addSlide("Why plain RL only matches a good rule",
    "Discussion: the finding is consistent with the literature, and the remedy used here is the one the literature suggests.");
  const lw = 6.6, y0 = TOP + 0.05, ch = 1.6;
  [["Sage et al., 2025", "Plain SAC \"fails to learn a useful policy\" for battery dispatch; starting from rule demonstrations beat the demonstrator."],
   ["CityLearn 2021 (Khattar & Jin, 2022)", "3 of the top 4 entries were worse than an hour-of-day rule; SAC, A2C, DDPG, DQN, PPO, TD3 all scored 1.09–1.20 (> 1 = worse)."],
   ["Ruddick et al., 2024 (real homes)", "Rules, MPC and a decision tree within 0.6 % of each other; RL still in training cost 25.5 % more."],
  ].forEach(([h1, body], i) => {
    const y = y0 + i * (ch + 0.2);
    card(s, M, y, lw, ch);
    text(s, h1, { x: M + 0.25, y: y + 0.15, w: lw - 0.5, h: 0.4 }, { fontSize: 16, bold: true, color: NAVY });
    text(s, body, { x: M + 0.25, y: y + 0.6, w: lw - 0.5, h: ch - 0.7 }, { fontSize: 14 });
  });
  const x = M + lw + 0.35, w = W - M - x;
  card(s, x, y0, w, 2.55, HILITE, "our answer");
  text(s, "Our answer: give RL the rule's knowledge", { x: x + 0.25, y: y0 + 0.15, w: w - 0.5, h: 0.45 }, { fontSize: 17, bold: true, color: NAVY });
  text(s, "Residual SAC learns a correction on top of the rule and starts from 20 k rule transitions — the only agent significantly better than the rule (+3.7 / +1.9 pp).",
    { x: x + 0.25, y: y0 + 0.7, w: w - 0.5, h: 1.7 }, { fontSize: 15 });
  card(s, x, y0 + 2.8, w, 2.6, TINT, "reactive baseline");
  text(s, "The reactive baseline", { x: x + 0.25, y: y0 + 2.95, w: w - 0.5, h: 0.45 }, { fontSize: 17, bold: true, color: NAVY });
  text(s, "It sees the current hour; the agent does not. Residual SAC still matches it (+0.7 / +0.3 pp, not significant). Adding that input means a new problem and a fresh test period (test-set reuse, Dwork et al., 2015): future work.",
    { x: x + 0.25, y: y0 + 3.5, w: w - 0.5, h: 1.8 }, { fontSize: 15 });
}
{
  const s = addSlide("Limitations and protocol deviations",
    "Reported honestly; none changes the main comparison on the test year.");
  const w = (CW - 0.3) / 2, y = TOP + 0.05, h = 5.3;
  [["Protocol deviations", [
      "The test year was evaluated once in v1, before the zero-export fix (a physics correction applied to all methods; every v2 choice made on validation)",
      "Residual SAC's warm-up was added after its first sweep (validation only); that sweep is kept as an ablation",
      "Tuning budget not exactly equal: SAC 10 settings, residual SAC, DQN and MaskablePPO 9 each",
    ]],
   ["Limitations", [
      "Hourly resolution: coarse evaluation can overstate savings (Pinter et al., 2025)",
      "The agent sees only the previous hour and no forecasts",
      "Validation numbers optimistic (end-of-episode credit, +1.1 pp for the rule); test < 0.1 pp",
      "Shaping γ = 1 vs. agent γ < 1: small bonus for stored energy",
      "2 tuning seeds; Australian homes + Korean tariff; fixed battery and export assumptions",
    ]]].forEach(([head, items], i) => {
    const x = M + i * (w + 0.3);
    card(s, x, y, w, h);
    text(s, head, { x: x + 0.3, y: y + 0.2, w: w - 0.6, h: 0.5 }, { fontSize: 20, bold: true, color: NAVY });
    bullets(s, items, { x: x + 0.3, y: y + 0.85, w: w - 0.6, h: h - 1.0 }, 17);
  });
}
{
  const s = addSlide("Conclusion", "Three take-aways and future work.", "DARK");
  const items = [
    ["Problem design mattered most.", "Modelling the zero-export inverter (v1 → v2) turned RL from losing to every rule into a competitive controller; the savings + shaping reward replaced −cost after pilots."],
    ["RL on top of a rule wins.", "From scratch, RL ≈ a tuned rule; residual SAC is significantly better: 17.7 % / 14.3 % saving, 68 % / 64 % of the oracle."],
    ["The remaining gap is information.", "A perfect forecast would add +11.9 / +9.1 pp; the controller itself is not the bottleneck."],
  ];
  items.forEach(([h1, body], i) => {
    const y = 1.55 + i * 1.45;
    s.addShape(pres.shapes.OVAL, { x: M, y: y + 0.05, w: 0.6, h: 0.6, fill: { color: AMBER }, line: { color: AMBER }, objectName: "number" });
    text(s, String(i + 1), { x: M, y: y + 0.05, w: 0.6, h: 0.6 }, { fontSize: 20, bold: true, color: NAVY, align: "center", valign: "middle" });
    text(s, h1, { x: M + 0.9, y, w: CW - 0.9, h: 0.45 }, { fontSize: 20, bold: true, color: WHITE });
    text(s, body, { x: M + 0.9, y: y + 0.5, w: CW - 0.9, h: 0.8 }, { fontSize: 16, color: ICE });
  });
  text(s, [{ text: "Future work:  ", options: { bold: true, color: AMBER } },
    { text: "load and PV forecasts as inputs · the current hour's measurement, on a fresh test period · half-hourly evaluation · battery and price sensitivity · degradation cost", options: { color: WHITE } }],
    { x: M, y: 6.0, w: CW, h: 0.8 }, { fontSize: 15 });
}
{
  const s = addSlide("Code, trained models and reproduction",
    "Everything needed to check the results is in the repository.");
  bullets(s, [
    ["Repository:", "github.com/lechi-lilov/rl-home-battery — README with setup and run instructions"],
    ["Models:", "models/ holds the 20 final models (best checkpoint, full config, learning curve; 4.3 MB)"],
    ["Tests:", "51 tests: environment, splits, reward sums, baselines, LP vs. environment, residual RL"],
    ["Reproducible:", "fixed seeds, exact package versions, every figure rebuilt by one script from results/, models/ and the data"],
  ], { x: M, y: TOP + 0.05, w: 5.9, h: 5.3 }, 18);
  const x = 6.85, w = W - M - x;
  card(s, x, TOP + 0.05, w, 5.3, "F3F4F6", "commands");
  text(s, [
    "pip install -r requirements.txt", "python -m pytest -q", "python -m baselines.evaluate_baselines",
    "python -m experiments.run_sweep sweep", "python -m experiments.run_sweep select", "python -m experiments.run_sweep final",
    "python -m experiments.evaluate_agents", "python -m experiments.value_of_information", "python -m scripts.make_figures",
  ].map((c, i, a) => ({ text: c, options: { breakLine: i < a.length - 1 } })),
  { x: x + 0.3, y: TOP + 0.3, w: w - 0.6, h: 4.8 }, { fontFace: "Courier New", fontSize: 14, color: INK, paraSpaceAfter: 8 });
}
{
  const s = addSlide("References", "Full list also in README.md.");
  const refs = [
    "Ausgrid, Solar Home Electricity Data (CC BY 3.0 AU); Ratnam et al., Int. J. Sustainable Energy, 2017",
    "KEPCO tariff table, effective 2023-05-16 (residential TOU, Jeju)",
    "Haarnoja et al., Soft Actor-Critic, ICML 2018",
    "Mnih et al., Human-level control through deep RL, Nature 2015",
    "Schulman et al., Proximal Policy Optimization Algorithms, 2017",
    "Silver, Allen, Tenenbaum, Kaelbling, Residual Policy Learning, arXiv:1812.06298, 2018",
    "DAWN: What Makes Value Learning Efficient in Residual RL?, arXiv:2602.10539, 2026",
    "Huang & Ontañón, Invalid Action Masking in Policy Gradient Algorithms, FLAIRS 2022",
    "Tang & Agrawal, Discretizing Continuous Action Space, AAAI 2020",
    "Chou et al., Beta Distribution for Stochastic Policy Gradients, ICML 2017",
    "Ng, Harada, Russell, Policy invariance under reward transformations, ICML 1999",
    "Hussain et al., MILP, MPC and RL for Battery Dispatch under TOU, arXiv:2609.14776, 2026",
    "Eimer, Lindauer, Raileanu, Hyperparameters in RL and How To Tune Them, ICML 2023",
    "Google, Deep Learning Tuning Playbook",
    "Agarwal et al., Deep RL at the Edge of the Statistical Precipice, NeurIPS 2021",
    "François-Lavet, Fonteneau, Ernst, How to Discount Deep RL, NIPS DRL Workshop 2015",
    "Bean & Khan, Solar and load predictions in residential battery scheduling, arXiv:1810.11178, 2018",
    "Pinter et al., Averaging favors MPC, arXiv:2510.25373, 2025",
    "Sage, Staniszewski, Zhao, Battery Dispatch with Deep RL from Rule-Based Demonstrations, arXiv:2504.04326, 2025",
    "Khattar & Jin, Winning the CityLearn Challenge, arXiv:2212.01939, 2022",
    "Ruddick et al., Real-world validation of safe RL, MPC and decision-tree HEMS, Energy and AI, 2024",
    "Dwork et al., Generalization in Adaptive Data Analysis and Holdout Reuse, NeurIPS 2015",
  ];
  const half = Math.ceil(refs.length / 2), w = (CW - 0.3) / 2;
  [refs.slice(0, half), refs.slice(half)].forEach((col, i) => {
    text(s, col.map((r, j) => ({ text: r, options: { breakLine: j < col.length - 1 } })),
      { x: M + i * (w + 0.3), y: TOP + 0.05, w, h: 5.4 }, { fontSize: 13, color: INK, paraSpaceAfter: 6 });
  });
}

pres.writeFile({ fileName: OUT }).then((f) => console.log("written", f));
