// End-semester MTP deck: the project told as a journey.
//   NODE_PATH=<dir with pptxgenjs> PPTX_SKILL=<pptx skill dir> node scripts/report/build_slides.js
// Chart numbers are read from committed result JSONs; the rest carry their repo source in the notes.
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(path.join(process.env.PPTX_SKILL, "scripts", "apply_theme.js"));

const REPO = path.resolve(__dirname, "..", "..");
const J = (p) => JSON.parse(fs.readFileSync(path.join(REPO, p), "utf8").replace(/\bNaN\b/g, "null"));
const OUT = path.join(REPO, "docs", "slides", "mtp_final_presentation.pptx");

const THEME = {
  name: "Neuro Pain", headFontFace: "Cambria", bodyFontFace: "Calibri",
  colors: { dk1: "1A1D3A", lt1: "FFFFFF", dk2: "3B4466", lt2: "F3F4F8", accent1: "E4572E", accent2: "2A78D6",
            accent3: "1BAF7A", accent4: "EDA100", accent5: "8A8984", accent6: "6250D6", hlink: "2A78D6", folHlink: "6250D6" },
};
const HEX = THEME.colors;
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "A bit-exact FPGA classifier for EEG pain intensity";
const C = pres.SchemeColor;

// ---------- layouts ----------
pres.defineSlideMaster({
  title: "DARK_TITLE", background: { color: C.text1 },
  objects: [
    { placeholder: { options: { name: "kicker", type: "body", x: 0.8, y: 1.5, w: 11.5, h: 0.5, fontSize: 16, bold: true, color: C.accent1, charSpacing: 2, margin: 0 }, text: "" } },
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.0, w: 11.7, h: 2.0, fontSize: 44, bold: true, color: C.background1, valign: "top", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 4.2, w: 11.5, h: 2.2, fontSize: 18, color: "CADCFC", valign: "top", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT", background: { color: C.background1 },
  margin: [0.5, 0.6, 0.6, 0.6],
  objects: [
    { placeholder: { options: { name: "kicker", type: "body", x: 0.6, y: 0.3, w: 10, h: 0.35, fontSize: 12, bold: true, color: C.accent1, charSpacing: 2, margin: 0 }, text: "" } },
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.62, w: 12.1, h: 0.85, fontSize: 30, bold: true, color: C.text1, margin: 0, valign: "top", align: "left" }, text: "" } },
    { text: { text: "EEG pain classifier on FPGA · MTP 2026", options: { x: 0.6, y: 7.05, w: 6, h: 0.3, fontSize: 10, color: "8A8984", margin: 0 } } },
  ],
  slideNumber: { x: 12.3, y: 7.05, w: 0.5, h: 0.3, fontSize: 10, color: "8A8984", align: "right" },
});

const SECTIONS = ["Opening", "The data fights back", "Building the chip", "On silicon", "Toward a real device", "Open problems and future", "Closing", "Backup"];
SECTIONS.forEach((t) => pres.addSection({ title: t }));
const content = (sec, kicker, title) => {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: sec });
  s.addText(kicker, { placeholder: "kicker" });
  s.addText(title, { placeholder: "title" });
  return s;
};

// ---------- helpers ----------
function card(s, x, y, w, h, head, body, opt = {}) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: opt.fill || C.background2 }, line: { color: opt.fill || C.background2 }, objectName: "card " + head });
  if (opt.num !== undefined) {
    s.addShape(pres.shapes.OVAL, { x: x + 0.25, y: y + 0.25, w: 0.5, h: 0.5, fill: { color: opt.numColor || C.accent1 }, line: { color: opt.numColor || C.accent1 } });
    s.addText(String(opt.num), { x: x + 0.25, y: y + 0.25, w: 0.5, h: 0.5, align: "center", valign: "middle", fontSize: 16, bold: true, color: C.background1, margin: 0, isTextBox: true });
  }
  const tx = opt.num !== undefined ? x + 0.9 : x + 0.25;
  s.addText(head, { x: tx, y: y + 0.2, w: w - (tx - x) - 0.2, h: 0.6, fontSize: opt.headSize || 18, bold: true, color: opt.headColor || C.text1, valign: "middle", margin: 0, isTextBox: true, fontFace: "Cambria" });
  if (body) s.addText(body, { x: x + 0.25, y: y + 0.9, w: w - 0.5, h: h - 1.05, fontSize: opt.bodySize || 15, color: opt.bodyColor || C.text2, valign: "top", margin: 0, isTextBox: true, paraSpaceAfter: 4 });
}
function stat(s, x, y, w, big, label, color) {
  s.addText(big, { x, y, w, h: 0.95, fontSize: 48, bold: true, color: color || C.accent1, margin: 0, isTextBox: true, fontFace: "Cambria" });
  s.addText(label, { x, y: y + 0.95, w, h: 0.75, fontSize: 14, color: C.text2, margin: 0, valign: "top", isTextBox: true });
}
function bullets(s, items, x, y, w, h, size = 16) {
  s.addText(items.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < items.length - 1 } })),
    { x, y, w, h, fontSize: size, color: C.text2, valign: "top", paraSpaceAfter: 8, margin: 0, isTextBox: true });
}
function flow(s, boxes, x, y, w, h, gap, fills) {
  const bw = (w - gap * (boxes.length - 1)) / boxes.length;
  boxes.forEach((b, i) => {
    const bx = x + i * (bw + gap);
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: bx, y, w: bw, h, rectRadius: 0.06, fill: { color: (fills && fills[i]) || C.text1 }, line: { color: (fills && fills[i]) || C.text1 } });
    s.addText(b, { x: bx + 0.05, y, w: bw - 0.1, h, align: "center", valign: "middle", fontSize: 14, color: C.background1, bold: true, margin: 0, isTextBox: true });
    if (i < boxes.length - 1) s.addShape(pres.shapes.RIGHT_TRIANGLE, { x: bx + bw + gap / 2 - 0.09, y: y + h / 2 - 0.12, w: 0.18, h: 0.24, rotate: 0, fill: { color: C.accent1 }, line: { color: C.accent1 }, flipH: false });
  });
}
const AX = { catAxisLabelColor: "3B4466", valAxisLabelColor: "3B4466", catAxisLabelFontSize: 12, valAxisLabelFontSize: 11,
  catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", titleFontFace: "+mn-lt", legendFontFace: "+mn-lt",
  valGridLine: { color: "E3E4EA", size: 0.75 }, catGridLine: { style: "none" }, dataLabelColor: "1A1D3A", dataLabelFontSize: 11, titleColor: "1A1D3A", titleFontSize: 13 };

// ================= 1. Title =================
let s = pres.addSlide({ masterName: "DARK_TITLE", sectionTitle: "Opening" });
s.addText("MAJOR TECHNICAL PROJECT · END-SEMESTER PRESENTATION", { placeholder: "kicker" });
s.addText("Can a chip read pain?", { placeholder: "title" });
s.addText([
  { text: "A bit-exact FPGA classifier for EEG pain intensity, and the road to a real-time device", options: { breakLine: true } },
  { text: " ", options: { breakLine: true } },
  { text: "[Your name, roll number]  ·  Supervisor: [name]  ·  IIT Mandi, December 2026", options: { fontSize: 15, color: "A9B3D1" } },
], { placeholder: "body" });
s.addNotes("Open with the question in the title. The talk is the story of the project: what we set out to build, what the data told us, how we built and verified the chip, and what we learned about how far an EEG pain device can really go. Fill in name, roll number and supervisor.");

// ================= 2. Problem =================
s = content("Opening", "WHY THIS PROJECT", "Pain is reported, not measured");
card(s, 0.6, 1.8, 3.9, 3.0, "Who can't report it", "Anaesthetised, sedated, very young or cognitively impaired patients. And self-reports are hard to compare between people.", { num: 1 });
card(s, 4.72, 1.8, 3.9, 3.0, "The brain answers fast", "Scalp EEG responds to a painful stimulus within a few hundred milliseconds (the N2–P2 response at the top of the head).", { num: 2 });
card(s, 8.84, 1.8, 3.9, 3.0, "A device must live at the edge", "Low power, fixed latency, no cloud, no floating-point workstation, so a small FPGA next to the amplifier.", { num: 3 });
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y: 5.2, w: 12.14, h: 1.45, rectRadius: 0.08, fill: { color: C.text1 }, line: { color: C.text1 } });
s.addText([
  { text: "Two questions.  ", options: { bold: true, color: C.accent1 } },
  { text: "1. How well can pain be graded (Low / Moderate / High) from three electrodes in people the model has never seen?  2. Can that exact model run on a chip with provable equivalence?", options: { color: C.background1 } },
], { x: 0.9, y: 5.2, w: 11.6, h: 1.45, fontSize: 17, valign: "middle", margin: 0, isTextBox: true });
s.addNotes("Motivation: an objective pain readout matters most for people who cannot speak for themselves. EEG is fast and non-invasive. A real device can't depend on a workstation, so the classifier has to fit on an FPGA. Our two questions: accuracy on unseen people, and whether the hardware gives exactly the software's answer.");

// ================= 3. Why hard =================
s = content("Opening", "THE DOMAIN", "Why this is hard: six things that fight you");
const hard = [
  ["Subjective labels", "The target is a 0–10 rating. Two people feel the same laser differently, and a rating drifts within a session."],
  ["Every brain differs", "Skull, cortex folding and electrode fit change the signal. Models that look great within a dataset fall to 58–68% on new people."],
  ["Confounds", "Laser power alone predicts the rating almost as well as the EEG. A model can learn the stimulus, not the pain."],
  ["Lab vs device", "Training data are 64-channel, average-referenced, ICA-cleaned by hand. A device has a few electrodes and no human cleaner."],
  ["Stimulus-locked", "The clearest pain signal is the response to a known stimulus. Real pain is ongoing and has no trigger."],
  ["Small signals, no margin", "µV-level signals; a rounding change in the input flipped gamma-power codes. Hardware must match training exactly."],
];
hard.forEach(([h, b], i) => card(s, 0.6 + (i % 3) * 4.12, 1.75 + Math.floor(i / 3) * 2.6, 3.9, 2.4, h, b, { bodySize: 14 }));
s.addNotes("This slide sets up why the numbers are what they are. Cross-subject transfer is the core difficulty: published 80-95% figures are almost all within-dataset, binary, 10-50 subjects; when tested on new people they fall (Mari 2023: 73 to 68/60 percent; qNOX AUC 0.52-0.67). The laser-power confound is measured in RESULTS.md. Lab preprocessing vs device and the stimulus lock are the two device gaps we later measured.");

// ================= 4. Journey timeline =================
s = content("Opening", "THE JOURNEY", "Six months, several changes of direction");
const tl = [
  ["Jun–Jul", "Threshold RTL, alpha/beta/theta features, LSTM on one dataset"],
  ["Aug", "9 datasets, 678 people. Memorisation test. Feature rebuild. The laser confound"],
  ["Nov 1–6", "16-feature linear model frozen. RTL written, bit-exact in simulation"],
  ["Nov 16–19", "Synthesis, netlist sims, AXI wrapper. First board dead on arrival"],
  ["Nov 19–20", "Replacement board: 5,722 / 5,722 bit-exact. ARM live chain"],
  ["Nov 21–27", "What limits a real device? Calibration, ongoing pain, lab amplifier link"],
];
s.addShape(pres.shapes.LINE, { x: 0.9, y: 3.05, w: 11.6, h: 0, line: { color: "C9CCD8", width: 2 } });
tl.forEach(([when, what], i) => {
  const x = 0.6 + i * 2.05;
  s.addShape(pres.shapes.OVAL, { x: x + 0.72, y: 2.85, w: 0.4, h: 0.4, fill: { color: i >= 4 ? C.accent1 : C.text1 }, line: { color: C.background1, width: 2 } });
  s.addText(when, { x, y: 2.1, w: 1.85, h: 0.6, fontSize: 17, bold: true, color: C.text1, align: "center", margin: 0, isTextBox: true, fontFace: "Cambria" });
  s.addText(what, { x: x + 0.02, y: 3.5, w: 1.85, h: 2.6, fontSize: 16, color: C.text2, align: "center", valign: "top", margin: 0, isTextBox: true });
});
s.addText("Every change of direction came from a measurement, and the negative results were kept so they are not repeated.", { x: 0.6, y: 6.3, w: 12.1, h: 0.5, fontSize: 16, italic: true, color: C.accent1, margin: 0, isTextBox: true });
s.addNotes("Dates from the git history. June-July: an early threshold RTL and an LSTM on ds005285. August: scaled to nine datasets and hit the wall (next slide). November: froze the model, wrote and verified the RTL, synthesis, the first Zybo was dead, the replacement gave 5,722/5,722 bit-exact. The deadline extension let us ask the device questions.");

// ================= 5. Memorisation =================
s = content("The data fights back", "CHAPTER 1 · THE WALL", "Every model landed near 45%, so we tested memorisation");
stat(s, 0.8, 1.9, 3.6, "99.99%", "training accuracy, gradient boosting with no regularisation", C.text1);
stat(s, 4.6, 1.9, 3.6, "40.4%", "validation accuracy on new people", C.accent1);
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 8.6, y: 1.8, w: 4.14, h: 4.6, rectRadius: 0.08, fill: { color: C.text1 }, line: { color: C.text1 } });
s.addText([
  { text: "Diagnosis", options: { bold: true, color: C.accent1, fontSize: 18, breakLine: true } },
  { text: "The features could separate training trials perfectly but carried almost nothing that transfers to a stranger.", options: { color: C.background1, breakLine: true } },
  { text: " ", options: { breakLine: true } },
  { text: "So the model, labels, split and recipe were not the problem. The feature set was.", options: { color: "CADCFC" } },
], { x: 8.9, y: 2.0, w: 3.6, h: 4.2, fontSize: 16, valign: "top", margin: 0, isTextBox: true });
bullets(s, [
  "An LSTM and decision trees converged to the same 45–48% band",
  "Per-subject normalisation made it worse (0.458 → 0.428): a person's average carries signal",
  "The original features (alpha/beta/theta) were chosen to fit an early RTL, not because they predict pain",
], 0.8, 4.0, 7.4, 2.6, 16);
s.addNotes("Source: RESULTS.md 'The diagnosis'. The memorisation test ruled out the model in one step. The key insight: the hardware had dictated the features (feature_vector_generator.v concatenated alpha, beta, theta), and those are the weakest predictors of laser pain. Numbers here are pooled software-exploration figures, not the hardware model.");

// ================= 6. Feature rebuild + confound =================
s = content("The data fights back", "CHAPTER 2 · LISTEN TO THE PHYSIOLOGY", "The evoked response beat the bands the hardware had chosen");
s.addChart(pres.charts.BAR, [{ name: "balanced accuracy", labels: ["all rich features (194)", "delta + gamma only (48)", "evoked potential only (32)", "old alpha/beta/theta (36)"], values: [0.4803, 0.4715, 0.4711, 0.4596] }], {
  x: 0.6, y: 1.7, w: 6.6, h: 4.9, barDir: "bar", chartColors: [HEX.accent2, HEX.accent2, HEX.accent2, HEX.accent2], invertedColors: [HEX.accent2],
  showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000", valAxisMinVal: 0.40, valAxisMaxVal: 0.50, valAxisLabelFormatCode: "0.00",
  showTitle: true, title: "pooled balanced accuracy, unseen subjects (software exploration)", showLegend: false, barGapWidthPct: 60, ...AX,
});
card(s, 7.6, 1.75, 5.14, 2.3, "+2.7 points from physiology", "Evoked-potential (N2/P2), delta and gamma features. 32 evoked columns alone beat all 36 alpha/beta/theta columns.", { fill: C.background2 });
card(s, 7.6, 4.3, 5.14, 2.3, "The uncomfortable result", "Laser power alone (no EEG): 0.4758. The EEG adds +1.88 points on top of it. We kept laser power out of the model and report the confound.", { fill: "FDECE7", headColor: C.accent1 });
s.addNotes("Source: RESULTS.md 'The one change that worked' and 'The uncomfortable result'. These are pooled figures from the exploration phase; the deployed model's dataset-macro number is 0.4384 (next slides). The confound slide is the honesty point: a model could have learned the stimulator setting. EEG adds +1.88 on top of laser power; in ds005280 two trigger codes with identical energies differ by 1.5 rating points, which no EEG can predict.");

// ================= 7. Deployed model + honest accuracy =================
s = content("The data fights back", "CHAPTER 3 · THE MODEL WE SHIPPED", "16 features, 8 bits, one linear layer: 0.4384 on unseen people");
flow(s, ["Cz, C3, C4\n1 kHz + trigger", "16 features\n(ERP, delta, gamma,\nHjorth, coupling)", "8-bit codes\n(bounds from\ntraining only)", "3 × 16 weights\n+ 3 biases", "argmax\nLow / Mod / High"], 0.6, 1.75, 12.14, 1.25, 0.35,
  [HEX.dk2, HEX.dk1, HEX.dk1, HEX.dk1, HEX.accent1]);
stat(s, 0.8, 3.45, 3.0, "0.4384", "dataset-macro balanced accuracy, 136 unseen people, 5,722 trials");
stat(s, 4.0, 3.45, 2.6, "0.3333", "chance for three grades", "8A8984");
bullets(s, [
  "Balanced: always saying 'Moderate' gets 43.7% plain accuracy, 33.3% balanced",
  "Dataset-macro: averaged per dataset, so a model can't win by recognising the dataset",
  "One locked subject split; test split never scored",
  "Published 80–95% figures: mostly binary, 23–48 subjects, mostly no held-out people. Tested externally: 58–68%",
], 7.0, 3.4, 5.74, 3.3, 15);
s.addNotes("The deployed model is not recurrent: 16 scalar features, clipped to 8-bit codes, a 3x16 linear head, argmax. Standardisation is folded into the weights. The AR (MVAR) columns were dropped: 0.4459 float with them vs 0.4386 without, inside the 1.5-point noise threshold, and it removes a per-trial least-squares solver. Hardware number is 0.4384. Easier framing: severe-or-not 0.6175 dataset-macro with a 2-output linear head on the same features (not built). Literature comparison is in the backup slide.");

// ================= 8. Architecture =================
s = content("Building the chip", "CHAPTER 4 · HARDWARE", "Reproducing scipy in silicon, bit for bit");
flow(s, ["4096-sample\nring buffer", "filtfilt engine\n4 biquads, 1 multiplier\nforward + reverse", "feature engine\n16 (A, B) pairs", "threshold\nquantizer\n8-bit codes", "linear classifier\n48 MACs, argmax"], 0.6, 1.75, 12.14, 1.35, 0.35);
const tricks = [
  ["Zero-phase filtering in hardware", "The model was trained on sosfiltfilt, so the core runs forward then reverse passes, including scipy's 27-sample padding and initial states."],
  ["No log, divide or square root", "Each feature is a ratio A/B, so 'f ≥ threshold' becomes the integer test A·2⁴⁰ ≥ C·B. Binary search gives the 8-bit code."],
  ["Gain-balanced biquads", "scipy puts the whole gain (7.7·10⁻⁹ for delta) in section 1. Redistributing it keeps every stage in range: same filter."],
  ["Slow, wide, cheap arithmetic", "A decision needs 46 ms of a 2 s epoch, so 72×72-bit products use shift-add, not DSP blocks."],
];
tricks.forEach(([h, b], i) => card(s, 0.6 + (i % 2) * 6.17, 3.45 + Math.floor(i / 2) * 1.75, 5.97, 1.6, h, b, { headSize: 16, bodySize: 14 }));
s.addNotes("Pipeline in pain_classifier_top.v. The trigger keeps 1 s pre and 2 s post. The filter engine runs 9 times per epoch (band x channel). Input is signed 20-bit with LSB 2^-10 uV; at 2^-6 rounding alone flipped codes. Only the 48x36 filter multiply and a 27x27 square use DSPs (10 DSP48 total). Plain Verilog-2005, synchronous reset, no latches.");

// ================= 9. Verification ladder =================
s = content("Building the chip", "CHAPTER 5 · PROOF, NOT HOPE", "A verification chain from float software to silicon");
const ladder = [
  ["Float software → integer golden model", "class identical on all 5,722 trials; 99.8% of codes identical"],
  ["Golden → RTL (Icarus)", "10 / 10 epochs bit-exact, incl. stress and all-zero"],
  ["Golden → AXI wrapper", "10 / 10 through AXI writes only"],
  ["Golden → post-synthesis and routed netlists", "10 / 10 exact"],
  ["Golden → silicon, Zybo Z7-10", "5,722 / 5,722 trials bit-exact, run twice"],
  ["ARM preprocessing on raw recordings → silicon", "145 / 145 results, every sample hash-checked, real time"],
];
ladder.forEach(([a, b], i) => {
  const y = 1.75 + i * 0.83, last = i >= 4;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6 + i * 0.25, y, w: 6.4 - i * 0.25, h: 0.68, rectRadius: 0.06, fill: { color: last ? C.accent1 : C.text1 }, line: { color: last ? C.accent1 : C.text1 } });
  s.addText(a, { x: 0.8 + i * 0.25, y, w: 6.1 - i * 0.25, h: 0.68, fontSize: 15, bold: true, color: C.background1, valign: "middle", margin: 0, isTextBox: true });
  s.addText(b, { x: 7.35 + i * 0.0, y, w: 5.4, h: 0.68, fontSize: 15, color: C.text2, valign: "middle", margin: 0, isTextBox: true });
});
s.addNotes("The golden model (hw_golden.py) is the contract. It is checked against float software on the whole validation set, and the RTL is checked against it bit for bit at every level. On silicon all 5,722 validation trials match in class, 3 logits and 16 codes. The board measured 0.4395 because two datasets put the stimulus at 1.1 s and the bitstream keeps 1.0 s pre-trigger; the board matched its golden expectation on every trial, so the difference is the input window, not the hardware.");

// ================= 10. Implementation numbers =================
s = content("Building the chip", "CHAPTER 6 · WHAT IT COSTS", "A third of a small FPGA, 46 ms per decision");
stat(s, 0.8, 1.9, 2.8, "30%", "of the LUTs of a Zynq-7010 (5,323 / 17,600)");
stat(s, 3.9, 1.9, 2.8, "10", "DSP blocks of 80; 22.5 BRAM36 of 60");
stat(s, 7.0, 1.9, 2.8, "46 ms", "processing after the 2 s epoch, at 50 MHz");
stat(s, 10.1, 1.9, 2.8, "0.15 W", "core, Vivado estimate (not yet measured on the board)");
card(s, 0.6, 4.3, 5.97, 2.3, "Timing closed with margin", "WNS +7.3 ns at 50 MHz (about 78 MHz possible). Real time needs only about 5 MHz. 0 latches, DRC clean, full system with PS7 + AXI routed.", { headSize: 16, bodySize: 15 });
card(s, 6.77, 4.3, 5.97, 2.3, "Why an FPGA if 5 MHz is enough?", "Not throughput: fixed latency, deterministic bit-exact behaviour, low power next to the amplifier, and room for a streaming core later.", { headSize: 16, bodySize: 15, fill: "FDECE7" });
s.addNotes("Out-of-context core, Vivado 2024.2, xc7z010clg400-1 (reports/SUMMARY.md). Full system with PS7: 5,958 LUT, WNS +7.024 ns, 1.576 W dominated by the PS. Energy per decision about 6.8 mJ (derived, vectorless). Power on the board is still to be measured with a USB meter.");

// ================= 11. Board story + live path =================
s = content("On silicon", "CHAPTER 7 · BOARD DAYS", "From a dead board to a live path in real time");
const bd = [
  ["First board dead", "No USB enumeration. Everything that could be verified without a board was done meanwhile."],
  ["Replacement: first time", "10 / 10 epochs, then all 5,722 trials bit-exact. On-chip latency equal to simulation, epoch for epoch."],
  ["The ARM chain", "Raw 63–64-channel frames at 4 Mbaud. The ARM does reference, filters and notch, like a product would."],
  ["A debugger trap", "The JTAG server re-armed a reset-vector catch and froze our startup loop. Fixed by jumping past the vectors."],
];
bd.forEach(([h, b], i) => card(s, 0.6 + i * 3.08, 1.75, 2.9, 2.75, h, b, { headSize: 16, bodySize: 14, num: i + 1, numColor: i === 0 ? HEX.accent1 : HEX.dk2 }));
flow(s, ["eego amplifier\n(lab, LSL)", "laptop bridge\nraw frames only", "UART\n4 Mbaud", "ARM\npreprocessing", "FPGA core\nclass"], 0.6, 4.95, 12.14, 1.1, 0.35, [HEX.dk2, HEX.dk2, HEX.dk2, HEX.dk1, HEX.accent1]);
s.addText("Real time at 1 kHz: results 47–74 ms after the epoch, 0 overruns. Lab amplifier link tested against a simulated amplifier; the real-amplifier run is pending lab time.", { x: 0.6, y: 6.2, w: 12.14, h: 0.6, fontSize: 14, color: C.text2, margin: 0, isTextBox: true });
s.addNotes("Board bring-up: docs/board_bringup.md. The reset-vector catch: hw_server re-arms DBGVCR, which halted the BSS clear loop; startup.S now branches past the vector area, and load_board.sh does rst -system before ps7_init. ARM chain: ds005284/sub-015 16/16 and ds005473/sub-011 129/129 bit-exact, hash = Python on 1.99 M frames. Lab amplifier: ANT Neuro eego EE-225 (eego mylab), LSL. The bridge (lsl_bridge.py) passed against a simulated LSL amplifier: 3/3 bit-exact, markers within -4..+2 ms. No electrical path from the board to the participant.");

// ================= 11b. Live demo =================
s = content("On silicon", "LIVE DEMO", "The chip, running on a real EEG stream");
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y: 1.75, w: 7.4, h: 4.85, rectRadius: 0.08, fill: { color: C.text1 }, line: { color: C.text1 }, objectName: "demo video frame" });
s.addText([
  { text: "Demo video or live run goes here", options: { bold: true, fontSize: 22, color: C.background1, breakLine: true } },
  { text: "Insert > Video > This Device, then size it to this frame", options: { fontSize: 15, color: "A9B3D1" } },
], { x: 0.9, y: 1.75, w: 6.8, h: 4.85, align: "center", valign: "middle", margin: 0, isTextBox: true });
const steps = [
  ["Stream", "EEG frames arrive at 1 kHz: a recording replayed in real time, or the lab amplifier over LSL"],
  ["Preprocess on the ARM", "Average reference, DC removal, 50 Hz notch, 20-bit conversion"],
  ["Classify on the FPGA", "On each stimulus marker: 46 ms after the 2 s window, Low / Moderate / High"],
  ["Check exactly", "At the end: ARM sample hash = Python, every result = golden model"],
];
steps.forEach(([h, b], i) => {
  const y = 1.75 + i * 1.22;
  s.addShape(pres.shapes.OVAL, { x: 8.35, y: y + 0.05, w: 0.45, h: 0.45, fill: { color: C.accent1 }, line: { color: C.accent1 } });
  s.addText(String(i + 1), { x: 8.35, y: y + 0.05, w: 0.45, h: 0.45, align: "center", valign: "middle", fontSize: 15, bold: true, color: C.background1, margin: 0, isTextBox: true });
  s.addText(h, { x: 9.0, y, w: 3.74, h: 0.45, fontSize: 16, bold: true, color: C.text1, valign: "middle", margin: 0, isTextBox: true });
  s.addText(b, { x: 9.0, y: y + 0.45, w: 3.74, h: 0.75, fontSize: 14, color: C.text2, valign: "top", margin: 0, isTextBox: true });
});
s.addNotes("Commands: docs/board_bringup.md (replay at 1 kHz: scripts/live/arm_stream.py --paced) and docs/live_demo.md (lab amplifier: scripts/live/lsl_bridge.py). Say clearly: without a laser stimulus the class is not a calibrated pain grade; the demo shows the real-time pipeline and its exact verification.");

// ================= 12. Device gates =================
s = content("Toward a real device", "CHAPTER 8 · THE QUESTION CHANGES", "The chip works. What limits a real device?");
const cf = J("outputs/causal_filter/causal_filter.json")["gate2_trigger_error_ms_vs_dataset_macro_shipped_model"];
const keys = Object.keys(cf).map(Number).sort((a, b) => a - b);
s.addChart(pres.charts.LINE, [{ name: "validation", labels: keys.map((k) => (k > 0 ? "+" : "") + k), values: keys.map((k) => cf[String(k)]) }], {
  x: 0.6, y: 1.7, w: 6.5, h: 4.4, chartColors: [HEX.accent2], lineSize: 2, lineDataSymbol: "circle", lineDataSymbolSize: 8,
  valAxisMinVal: 0.36, valAxisMaxVal: 0.47, valAxisLabelFormatCode: "0.00", showLegend: false, showTitle: true,
  title: "trigger error (ms) vs balanced accuracy, shipped model", ...AX,
});
s.addText("Safe band: about −50 to +100 ms", { x: 0.6, y: 6.15, w: 6.5, h: 0.4, fontSize: 14, italic: true, color: C.accent1, margin: 0, isTextBox: true });
const gates = [
  ["Streaming (causal) filters?", "Yes. No measurable cost once windows allow for filter delay (0.4368 vs 0.4384).", HEX.accent3],
  ["How precise must the stimulus marker be?", "About 50 ms early to 100 ms late.", HEX.accent3],
  ["Can the EEG find the stimulus itself?", "Not yet: a learned sliding-window detector finds 18% of stimuli at 1 false alarm per minute (template: 12%).", HEX.accent1],
];
gates.forEach(([q, a, col], i) => {
  const y = 1.75 + i * 1.6;
  s.addShape(pres.shapes.OVAL, { x: 7.5, y: y + 0.08, w: 0.32, h: 0.32, fill: { color: col }, line: { color: col } });
  s.addText(q, { x: 8.0, y, w: 4.74, h: 0.5, fontSize: 16, bold: true, color: C.text1, margin: 0, isTextBox: true, valign: "middle" });
  s.addText(a, { x: 8.0, y: y + 0.5, w: 4.74, h: 0.95, fontSize: 15, color: C.text2, margin: 0, isTextBox: true, valign: "top" });
});
s.addNotes("RESULTS.md 'Toward a continuous device'. Gate 1: causal filters cost nothing with delay-compensated windows (0.4344 with one 120 ms shift chosen on training subjects, 0.4368 per band); shipped weights alone drop to 0.3967. Gate 2: early triggers hurt more than late ones. Gate 3: generic Cz matched filter 12%; learned detector on the 16 features every 50 ms (sliding windows, 'no stimulus' class) 18.4% at 1 FA/min, AUC 0.81 vs quiet EEG but 0.69 vs misaligned windows: it can't time the stimulus. Full-cap spatial filters untried. Conclusion: a continuous device works with a stimulus marker; trigger-free does not yet.");

// ================= 13. Accuracy levers =================
s = content("Toward a real device", "CHAPTER 9 · WHERE ACCURACY CAN COME FROM", "More data didn't help. Twenty calibration stimuli did");
const cc = J("outputs/multi_event/multi_event.json")["calibration_controls_three_class"]["dataset_macro"];
const arms = [["rating prior only", "labels_only"], ["laser setting", "laser"], ["EEG (device)", "eeg"], ["EEG + laser setting", "eeg_laser"]];
s.addChart(pres.charts.BAR, [
  { name: "uncalibrated", labels: arms.map((a) => a[0]), values: arms.map((a) => cc[a[1]]) },
  { name: "calibrated (20 stimuli)", labels: arms.map((a) => a[0]), values: arms.map((a) => cc[a[1] + "+cal"]) },
], { x: 0.6, y: 1.7, w: 7.0, h: 4.9, barDir: "col", chartColors: ["A9C8EF", HEX.accent2], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000",
  valAxisMinVal: 0.25, valAxisMaxVal: 0.60, valAxisLabelFormatCode: "0.00", showLegend: true, legendPos: "t", legendFontSize: 12, legendColor: "3B4466",
  showTitle: true, title: "three-class balanced accuracy, 111 validation subjects", barGapWidthPct: 50, ...AX });
const lc = J("outputs/learning_curve/learning_curve.json")["curve"]["linear16"]["points_per_doubling"];
card(s, 7.95, 1.75, 4.79, 1.55, "More data: no", `The device's linear head gains +${lc} points per doubling of training people. It is saturated.`, { headSize: 16, bodySize: 14 });
card(s, 7.95, 3.45, 4.79, 1.55, "Averaging stimuli: worse", "0.4384 → 0.35 over 10 stimuli. The EEG tracks changes within a person (r 0.45), not their level.", { headSize: 16, bodySize: 14 });
card(s, 7.95, 5.15, 4.79, 1.55, "Calibration: +7.2 points", "3 bias numbers from the first 20 stimuli. Paired 95% CI +2.3 to +13.5. Best: 0.55 three-class, 0.70 severe.", { headSize: 16, bodySize: 14, fill: "FDECE7", headColor: C.accent1 });
s.addNotes("RESULTS.md 'Where accuracy can come from'. Calibration controls: same 3,080 trials for every arm, subject bootstrap within dataset. Calibration doesn't work through the rating prior alone (0.318). Best measured configuration: EEG + stimulator setting + calibration, 0.5485 three-class and 0.7012 severe. On the device: 3 writable bias registers and a 4-18 minute calibration run. Subset numbers carry +-3 to 6 points of subject-sampling uncertainty.");

// ================= 14. Ongoing pain =================
s = content("Toward a real device", "CHAPTER 10 · BEYOND THE LASER", "Can EEG follow ongoing pain? Weakly, but yes");
const ho = J("outputs/continuous_pain/continuous_pain.json")["held_out"];
const rows = [["heat temperature", "temperature_only"], ["clock (time in run)", "time_only"], ["EEG, Cz/C3/C4", "eeg_cz3"], ["EEG, full cap", "eeg_full"]];
s.addChart(pres.charts.BAR, [{ name: "subjects beyond circular-shift null", labels: rows.map((r) => r[0]), values: rows.map((r) => ho[r[1]].summary.frac_beyond_circular_null) }], {
  x: 0.6, y: 1.7, w: 6.6, h: 4.3, barDir: "bar", chartColors: [HEX.accent1, HEX.accent5, HEX.accent3, HEX.accent2], invertedColors: [HEX.accent2], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0%",
  valAxisMinVal: 0, valAxisMaxVal: 1.1, valAxisLabelFormatCode: "0%", showLegend: false, showTitle: true, title: "31 held-out people: tracking beyond chance (circular-shift null)", barGapWidthPct: 50, ...AX });
s.addText("ds008349: 124 adults, sustained heat at 3 levels, continuous pain slider, 63-channel EEG", { x: 0.6, y: 6.1, w: 6.6, h: 0.5, fontSize: 13, italic: true, color: C.text2, margin: 0, isTextBox: true });
bullets(s, [
  `Within a person, causal, new people: median r ${ho.eeg_full.summary.r_time_median.toFixed(2)}, right direction at ${Math.round(ho.eeg_full.summary.transition_sign_agreement * 100)}% of level changes`,
  "Beats a clock in paired tests (p = 0.003) and survives detrending",
  "Adds information beyond the heat temperature (residual r 0.20)",
  "Cannot tell who hurts more (between-person r ≈ 0)",
  "Fake triggers on the shipped core: no relation to pain (r 0.017)",
], 7.6, 1.8, 5.14, 4.8, 16);
s.addNotes("RESULTS.md 'Can EEG track ongoing pain continuously?'. The block order is fixed, so time-in-run predicts the level; every test is compared to a time-only model. Split fixed before any result (92 dev / 31 held-out). Passive runs (heat, no rating) still beat a clock, full cap weaker. Fake-trigger test: 35,178 windows, balanced 0.339 vs chance 0.333 against heat level, 82% Low.");

// ================= 15. Open problems =================
s = content("Open problems and future", "CHAPTER 11 · THE UNRESOLVED", "What nobody can do yet, and what might work");
const open = [
  ["A person's pain level", "EEG tracks change, not level, between people.", "Per-user calibration (measured +7.2); periodic recalibration for drift"],
  ["Trigger-free operation", "Sliding windows + learned detector: 18% of stimuli; timing is the limit.", "Full-cap spatial filters; the ARM already sees all channels"],
  ["A strong continuous signal", "Ongoing pain r ≈ 0.2, partly task-related.", "Full-cap learned features, longer windows, pain vs attention controls"],
  ["Ground truth itself", "Ratings are subjective and drift.", "Multimodal labels, repeated probes, clinical scales"],
];
s.addText("problem", { x: 0.6, y: 1.65, w: 3.2, h: 0.35, fontSize: 13, bold: true, color: "8A8984", margin: 0, isTextBox: true });
s.addText("what we measured", { x: 4.0, y: 1.65, w: 3.9, h: 0.35, fontSize: 13, bold: true, color: "8A8984", margin: 0, isTextBox: true });
s.addText("candidate solution", { x: 8.1, y: 1.65, w: 4.6, h: 0.35, fontSize: 13, bold: true, color: "8A8984", margin: 0, isTextBox: true });
open.forEach(([p, m, sol], i) => {
  const y = 2.05 + i * 1.05;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y, w: 12.14, h: 0.95, rectRadius: 0.06, fill: { color: i % 2 ? C.background1 : C.background2 }, line: { color: C.background2 } });
  s.addText(p, { x: 0.8, y, w: 3.0, h: 0.95, fontSize: 16, bold: true, color: C.text1, valign: "middle", margin: 0, isTextBox: true, fontFace: "Cambria" });
  s.addText(m, { x: 4.0, y, w: 3.9, h: 0.95, fontSize: 14, color: C.text2, valign: "middle", margin: 0, isTextBox: true });
  s.addText(sol, { x: 8.1, y, w: 4.5, h: 0.95, fontSize: 14, color: C.accent1, bold: true, valign: "middle", margin: 0, isTextBox: true });
});
s.addText("The gap to a clinical device is a research problem, not an engineering one: the hardware is ready for whichever model answers it.", { x: 0.6, y: 6.35, w: 12.14, h: 0.5, fontSize: 15, italic: true, color: C.text1, margin: 0, isTextBox: true });
s.addNotes("This is the ambiguity slide. Be clear about what is measured and what is a hypothesis. The candidate solutions are untested except calibration. Pain vs attention: in passive runs the full-cap signal weakens, so part of it depends on doing the rating task.");

// ================= 16. Future branches =================
s = content("Open problems and future", "CHAPTER 12 · WHERE THIS GOES NEXT", "Research branches for the product");
const fut = [
  ["Near term", HEX.accent3, ["On-device calibration: 3 writable bias registers", "Streaming core: forward-only filters, no epoch buffer", "Live run with the lab's eego amplifier"]],
  ["Research", HEX.accent2, ["Continuous neurofeedback index (Path C)", "Trigger-free detection with full-cap spatial filters", "Transfer to contact heat (ds006374) and chronic pain"]],
  ["Product", HEX.accent1, ["ADS1299 analog front end (design only now; needs isolation and a safety case)", "Zynq running Linux receives LSL itself: no laptop", "Artifact gate in hardware (blink → no decision)"]],
];
fut.forEach(([h, col, items], i) => {
  const x = 0.6 + i * 4.12;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.75, w: 3.9, h: 0.7, rectRadius: 0.08, fill: { color: col }, line: { color: col } });
  s.addText(h, { x, y: 1.75, w: 3.9, h: 0.7, fontSize: 20, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0, isTextBox: true, fontFace: "Cambria" });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 2.6, w: 3.9, h: 3.6, rectRadius: 0.08, fill: { color: C.background2 }, line: { color: C.background2 } });
  bullets(s, items, x + 0.25, 2.85, 3.45, 3.25, 17);
});
s.addNotes("Every branch starts from a measured result: calibration is the largest lever; causal filters are free; the eego bridge is built; ongoing-pain tracking exists but is weak; the ADS1299 stays design-only because a custom front end on a human needs galvanic isolation and its own safety case. The filter engine, feature engine, quantizer and linear classifier carry over to a streaming core.");

// ================= 17. Impact (draft for the student) =================
s = content("Closing", "WHAT THIS MTP GAVE US", "What we take away (draft: rewrite in your own words)");
const imp = [
  ["Measure before believing", "A memorisation test saved weeks. The negative results were as useful as the positive ones."],
  ["Honesty is a design choice", "Balanced, dataset-macro, unseen people, confounds reported. A lower number that holds up."],
  ["Full stack, one contract", "Signal processing, ML, RTL, verification, embedded C and a board, all held to one golden model."],
  ["Hardware teaches patience", "A dead board, a debugger trap, a 15-minute simulation per epoch. Plan around what can fail."],
];
imp.forEach(([h, b], i) => card(s, 0.6 + (i % 2) * 6.17, 1.75 + Math.floor(i / 2) * 2.45, 5.97, 2.25, h, b, { num: i + 1, bodySize: 15 }));
s.addNotes("DRAFT: this slide is personal; rewrite it in your own words. Suggested themes from the project history: learning to trust measurements over intuition, reporting the honest number, working across the whole stack, and handling hardware setbacks.");

// ================= 18. Summary =================
s = pres.addSlide({ masterName: "DARK_TITLE", sectionTitle: "Closing" });
s.addText("SUMMARY", { placeholder: "kicker" });
s.addText("A working, verified pain classifier on a chip, and a measured map of what's left", { placeholder: "title" });
s.addText([
  { text: "0.4384 on unseen people (chance 0.333)   ·   5,722 / 5,722 trials bit-exact on silicon   ·   real-time live path", options: { breakLine: true } },
  { text: "Calibration +7.2 points   ·   streaming filters free   ·   ongoing pain trackable within a person", options: { breakLine: true } },
  { text: " ", options: { breakLine: true } },
  { text: "Thank you. Questions?", options: { bold: true, color: "FFFFFF", fontSize: 24 } },
], { placeholder: "body" });
s.addNotes("Close on the two answers to the two opening questions, then the measured map of the device problem.");

// ================= Backup =================
s = content("Backup", "BACKUP", "Comparison with published pain decoding");
const rowsT = [
  ["Study", "Stimulus", "N", "Classes", "Protocol", "Result"],
  ["This work", "Laser", "678 (136 unseen)", "3", "held-out subjects, balanced, dataset-macro", "0.4384"],
  ["Huang 2013", "Laser", "n/r", "2", "within / cross-individual", "86.3% / 80.3%"],
  ["Vijayakumar 2017", "Tonic heat", "25", "10 / 2", "leave-one-subject-out", "89.5% / 95.3%"],
  ["Mari 2023", "Pressure", "25 + 15", "2", "CV → external sets", "73.2% → 68.3 / 60.4%"],
  ["Mari 2026", "Pressure", "40 + 51 + 25", "2", "internal → external", "64% → 58%"],
  ["Kong 2025 (qNOX)", "Clinical", "83", "2", "independent validation", "AUC 0.52–0.67"],
];
s.addTable(rowsT.map((r, i) => r.map((c) => ({ text: c, options: { bold: i === 0 || r[0] === "This work", color: i === 0 ? "FFFFFF" : "1A1D3A", fill: { color: i === 0 ? HEX.dk1 : (r[0] === "This work" ? "FDECE7" : (i % 2 ? "FFFFFF" : HEX.lt2)) } } }))),
  { x: 0.6, y: 1.75, w: 12.14, colW: [2.2, 1.4, 1.9, 1.1, 3.4, 2.14], fontSize: 14, fontFace: "Calibri", border: { type: "solid", pt: 0.5, color: "D5D8E2" }, rowH: 0.55, valign: "middle" });
s.addText("Sources: docs/literature_review.md (full text or abstract, as marked there). High accuracies are mostly binary, small and mostly without held-out people; external validation falls to 58–68%.", { x: 0.6, y: 6.0, w: 12.14, h: 0.7, fontSize: 13, color: C.text2, margin: 0, isTextBox: true });
s.addNotes("Use if asked why 44% is meaningful against published 80-90% figures.");

s = content("Backup", "BACKUP", "Resources, timing and power");
const res = [
  ["Metric", "Core (out of context)", "Full system (PS7 + AXI + core)"],
  ["Slice LUT (of 17,600)", "5,323 (30.2%)", "5,958 (33.9%)"],
  ["Slice FF (of 35,200)", "5,031 (14.3%)", "5,722 (16.3%)"],
  ["BRAM36 (of 60)", "22.5", "22.5"],
  ["DSP48 (of 80)", "10", "10"],
  ["Timing at 50 MHz", "WNS +7.279 ns", "WNS +7.024 ns"],
  ["Power (Vivado vectorless)", "0.148 W", "1.576 W (PS dominates)"],
  ["Latency", "2.31 M cycles = 46 ms after the 2 s epoch", "same, measured on silicon"],
];
s.addTable(res.map((r, i) => r.map((c) => ({ text: c, options: { bold: i === 0, color: i === 0 ? "FFFFFF" : "1A1D3A", fill: { color: i === 0 ? HEX.dk1 : (i % 2 ? "FFFFFF" : HEX.lt2) } } }))),
  { x: 0.6, y: 1.75, w: 12.14, colW: [3.6, 4.4, 4.14], fontSize: 15, fontFace: "Calibri", border: { type: "solid", pt: 0.5, color: "D5D8E2" }, rowH: 0.55, valign: "middle" });
s.addNotes("reports/SUMMARY.md and reports/bd/. On-board power measurement is still to do.");

s = content("Backup", "BACKUP", "Live demo: safety and what it shows");
card(s, 0.6, 1.75, 5.97, 4.85, "Safety", "The eego is a CE-marked medical amplifier with an electrically separated USB port. The laptop and Zybo only receive data over the network: no electrical path to the participant. Recording stays within the lab's ethics approval; any stimulus must be one the approval covers.", { bodySize: 15 });
card(s, 6.77, 1.75, 5.97, 4.85, "What the demo can honestly claim", "A real person's EEG through the board in real time, ARM preprocessing and FPGA classification, with an exact check at the end (sample hash and every result = golden model). Without a laser stimulus the class is not a calibrated pain grade, and we say so.", { bodySize: 15, fill: "FDECE7" });
s.addNotes("docs/live_demo.md. OpenViBE has an EEGO acquisition driver and LSL output; the bridge resamples to 1 kHz and takes triggers from LSL markers or a key press.");

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
