// End-semester MTP deck in the Blueprint Classic style (docs/BLUEPRINT_CLASSIC.md).
//   .venv/bin/python scripts/report/blueprint_figures.py          (figures first)
//   NODE_PATH=<dir with pptxgenjs> PPTX_SKILL=<pptx skill dir> node scripts/report/build_slides.js
// Numbers come from the report (docs/report/report.md) and the committed result JSONs.
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(path.join(process.env.PPTX_SKILL, "scripts", "apply_theme.js"));

const REPO = path.resolve(__dirname, "..", "..");
const FIG = path.join(REPO, "docs", "slides", "fig");
const OUT = path.join(REPO, "docs", "slides", "mtp_final_presentation.pptx");
const J = (p) => JSON.parse(fs.readFileSync(path.join(REPO, p), "utf8").replace(/\bNaN\b/g, "null"));

const THEME = {
  name: "Blueprint Classic", headFontFace: "Cambria", bodyFontFace: "Calibri",
  colors: { dk1: "1A202C", lt1: "FFFFFF", dk2: "1B2A41", lt2: "F2F4F7", accent1: "1F4E79", accent2: "9B2C2C",
            accent3: "2F6B4F", accent4: "A0522D", accent5: "5B3E7A", accent6: "2F6F73", hlink: "1F4E79", folHlink: "5B3E7A" },
};
// tokens (hex) from the blueprint
const T = { navy900: "1B2A41", navy700: "1F4E79", heading: "1B2A41", ink: "1A202C", muted: "5F6B7A", footer: "8A94A3",
            card: "F2F4F7", zebra: "F5F7FA", hairline: "D5DBE3", burgundy: "9B2C2C", burgDark: "B04A4A", forest: "2F6B4F",
            steel: "3E6A8A", ice: "B8C7D9", eyebrow: "5B7A99", white: "FFFFFF" };   // docs/blueprint-classic.tokens.json

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";
pres.theme = { headFontFace: "Cambria", bodyFontFace: "Calibri" };
pres.title = "EEG pain-intensity classifier on a Zynq-7010 FPGA";
const FOOT = "EEG pain classifier  ·  Zynq-7010 (Zybo Z7-10)  ·  MTP end-semester review";

pres.defineSlideMaster({
  title: "TITLE", background: { path: path.join(FIG, "bg_title.png") },
  objects: [{ placeholder: { options: { name: "title", type: "title", x: 0.75, y: 1.55, w: 11.8, h: 1.7, fontFace: "Cambria", fontSize: 40, bold: true, color: T.white, align: "left", valign: "top", margin: 0 }, text: "" } }],
});
pres.defineSlideMaster({
  title: "DARK", background: { path: path.join(FIG, "bg_dark.png") },
  objects: [{ placeholder: { options: { name: "title", type: "title", x: 0.75, y: 0.55, w: 11.8, h: 0.8, fontFace: "Cambria", fontSize: 32, bold: true, color: T.white, align: "left", valign: "top", margin: 0 }, text: "" } }],
});
pres.defineSlideMaster({
  title: "CONTENT", background: { color: T.white },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.55, y: 0.5, w: 12.2, h: 0.62, fontFace: "Cambria", fontSize: 28, bold: true, color: T.heading, align: "left", valign: "top", margin: 0 }, text: "" } },
    { text: { text: FOOT, options: { x: 0.55, y: 7.02, w: 9, h: 0.3, fontSize: 9, color: T.footer, margin: 0 } } },
  ],
  slideNumber: { x: 12.25, y: 7.02, w: 0.55, h: 0.3, fontSize: 9, color: T.footer, align: "right" },
});

const SECTIONS = ["Introduction", "Data and model", "Hardware", "Results", "Toward a device", "Summary", "Backup"];
SECTIONS.forEach((t) => pres.addSection({ title: t }));

function content(sec, eyebrow, title) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: sec });
  s.addText(eyebrow.toUpperCase(), { x: 0.55, y: 0.24, w: 10, h: 0.26, fontSize: 11, bold: true, color: T.eyebrow, charSpacing: 3, margin: 0, isTextBox: true });
  s.addText(title, { placeholder: "title" });
  return s;
}
function pngSize(p) {
  const b = fs.readFileSync(p);
  return [b.readUInt32BE(16), b.readUInt32BE(20)];
}
// fit an image inside a box, keeping its aspect ratio (top-left aligned unless center)
function fig(s, name, x, y, w, h, center = true) {
  const p = path.join(FIG, name);
  const [pw, ph] = pngSize(p);
  let iw = w, ih = (w * ph) / pw;
  if (ih > h) { ih = h; iw = (h * pw) / ph; }
  const ix = center ? x + (w - iw) / 2 : x, iy = center ? y + (h - ih) / 2 : y;
  s.addImage({ path: p, x: ix, y: iy, w: iw, h: ih, altText: name.replace(/_/g, " ").replace(".png", "") });
  return { x: ix, y: iy, w: iw, h: ih };
}
// side panel: paragraphs with a bold lead-in; height sized to the text by the caller
function panel(s, x, y, w, h, paras, size = 14) {
  s.addShape(pres.shapes.RECTANGLE, { x, y, w, h, fill: { color: T.card }, line: { color: T.card } });
  const runs = [];
  paras.forEach(([lead, text], i) => {
    runs.push({ text: lead + " ", options: { bold: true, color: T.ink } });
    runs.push({ text, options: { color: T.ink, breakLine: i < paras.length - 1 } });
  });
  s.addText(runs, { x: x + 0.22, y: y + 0.18, w: w - 0.44, h: h - 0.36, fontSize: size, valign: "top", margin: 0, paraSpaceAfter: 9, isTextBox: true });
}
function stat(s, x, y, w, h, value, label, sub, valueColor) {
  s.addShape(pres.shapes.RECTANGLE, { x, y, w, h, fill: { color: T.card }, line: { color: T.card } });
  s.addText(value, { x: x + 0.2, y: y + 0.12, w: w - 0.4, h: 0.5, fontFace: "Cambria", fontSize: 26, bold: true, color: valueColor || T.navy700, margin: 0, isTextBox: true });
  s.addText(label, { x: x + 0.2, y: y + 0.66, w: w - 0.4, h: 0.3, fontSize: 13, bold: true, color: T.ink, margin: 0, isTextBox: true });
  if (sub) s.addText(sub, { x: x + 0.2, y: y + 0.96, w: w - 0.4, h: h - 1.02, fontSize: 11, color: T.muted, margin: 0, valign: "top", isTextBox: true });
}
function step(s, x, y, w, h, n, head, body) {
  s.addShape(pres.shapes.RECTANGLE, { x, y, w, h, fill: { color: T.card }, line: { color: T.card } });
  s.addShape(pres.shapes.OVAL, { x: x + 0.22, y: y + 0.22, w: 0.5, h: 0.5, fill: { color: T.navy700 }, line: { color: T.navy700 } });
  s.addText(String(n), { x: x + 0.22, y: y + 0.22, w: 0.5, h: 0.5, align: "center", valign: "middle", fontSize: 16, bold: true, color: T.white, margin: 0, isTextBox: true });
  s.addText(head, { x: x + 0.88, y: y + 0.2, w: w - 1.05, h: 0.56, fontFace: "Cambria", fontSize: 16, bold: true, color: T.heading, valign: "middle", margin: 0, isTextBox: true });
  s.addText(body, { x: x + 0.22, y: y + 0.88, w: w - 0.44, h: h - 1.0, fontSize: 15, color: T.ink, valign: "top", margin: 0, isTextBox: true });
}
// table: rows = arrays of strings; boldCells(r, c) -> {bold, color}
function table(s, rows, x, y, w, colW, opt = {}) {
  const fs_ = opt.fontSize || 13;
  const data = rows.map((r, i) => r.map((c, j) => {
    const hdr = i === 0;
    const extra = (!hdr && opt.style) ? (opt.style(i, j, c) || {}) : {};
    return { text: c, options: {
      bold: hdr || extra.bold || false, color: hdr ? T.white : (extra.color || T.ink),
      fill: { color: hdr ? T.navy900 : (extra.fill || (i % 2 ? T.white : T.zebra)) },
      align: (opt.align && opt.align[j]) || "left" } };
  }));
  s.addTable(data, { x, y, w, colW, fontSize: fs_, fontFace: "Calibri", border: { type: "solid", pt: 0.5, color: T.hairline },
    rowH: opt.rowH || 0.38, valign: "middle", margin: [0.04, 0.08, 0.04, 0.08] });
}
const note = (s, text, y = 6.62) => s.addText(text, { x: 0.55, y, w: 12.2, h: 0.32, fontSize: 11, italic: true, color: T.muted, margin: 0, isTextBox: true });

// ===================================================================== 1. Title
let s = pres.addSlide({ masterName: "TITLE", sectionTitle: "Introduction" });
s.addText("MAJOR TECHNICAL PROJECT  ·  END-SEMESTER REVIEW", { x: 0.75, y: 1.05, w: 11, h: 0.35, fontSize: 13, bold: true, color: T.ice, charSpacing: 3, margin: 0, isTextBox: true });
s.addText("EEG Pain-Intensity Classifier on a Zynq-7010 FPGA", { placeholder: "title" });
s.addText("Grades pain as Low, Moderate or High from three scalp electrodes, in people the model has never seen, with the chip giving exactly the software's answer.",
  { x: 0.75, y: 3.2, w: 11.4, h: 0.8, fontSize: 18, color: T.ice, margin: 0, valign: "top", isTextBox: true });
const chips = [["ACCURACY", "0.4384", "chance 0.333"], ["ON SILICON", "5,722 / 5,722", "trials bit-exact"], ["LATENCY", "46 ms", "per decision, 50 MHz"],
               ["LOGIC USED", "30 %", "of the LUTs"], ["POWER", "0.15 W", "core, Vivado estimate"]];
chips.forEach(([lab, val, sub], i) => {
  const x = 0.75 + i * 2.38;
  s.addShape(pres.shapes.RECTANGLE, { x, y: 4.35, w: 2.2, h: 1.2, fill: { color: T.navy900 }, line: { color: T.steel, width: 1 } });
  s.addText(lab, { x: x + 0.16, y: 4.45, w: 1.9, h: 0.26, fontSize: 10, bold: true, color: T.ice, charSpacing: 2, margin: 0, isTextBox: true });
  s.addText(val, { x: x + 0.16, y: 4.72, w: 1.95, h: 0.42, fontFace: "Cambria", fontSize: 20, bold: true, color: T.white, margin: 0, isTextBox: true });
  s.addText(sub, { x: x + 0.16, y: 5.14, w: 1.95, h: 0.3, fontSize: 10.5, color: T.ice, margin: 0, isTextBox: true });
});
s.addText("[Student name, roll number]   ·   Supervisor: [name]   ·   IIT Mandi   ·   December 2026",
  { x: 0.75, y: 6.35, w: 11.5, h: 0.35, fontSize: 13, color: T.ice, margin: 0, isTextBox: true });
s.addNotes("Fill in name, roll number and supervisor. One-line story: we built an EEG pain classifier, put it on an FPGA, proved the chip matches the software on every validation trial, and measured what still limits a real device.");

// ===================================================================== 2. Objective
s = content("Introduction", "Introduction", "Objective: grade pain from EEG on a small FPGA");
s.addText("Pain is reported, not measured. People under anaesthesia, sedated patients and young children cannot report it. Scalp EEG reacts to a painful stimulus within a few hundred milliseconds, so it can give an objective reading, if a small device can compute it next to the amplifier.",
  { x: 0.55, y: 1.25, w: 12.2, h: 0.85, fontSize: 15, color: T.ink, margin: 0, valign: "top", isTextBox: true });
table(s, [
  ["Parameter", "Target"],
  ["Output", "3 grades: Low (rating < 4), Moderate (4 to < 7), High (≥ 7) on a 0–10 scale"],
  ["Input", "Cz, C3, C4 at 1 kHz plus a stimulus trigger"],
  ["Test people", "Only people the model never saw (held-out subjects)"],
  ["Accuracy", "Clearly above chance (0.333), measured with balanced accuracy"],
  ["Equivalence", "Chip output = software output, bit for bit"],
  ["Latency", "Result well under 1 s after the 2 s response window"],
  ["Platform", "Zynq-7010 (Zybo Z7-10), no floating point"],
], 0.55, 2.3, 7.7, [1.6, 6.1], { fontSize: 13, rowH: 0.47 });
panel(s, 8.55, 2.3, 4.2, 3.1, [
  ["Deliverables:", ""],
  ["1.", "Trained model, frozen and exported as integers."],
  ["2.", "Verilog RTL core and an AXI-Lite wrapper."],
  ["3.", "Board prototype with ARM preprocessing, real time."],
  ["4.", "Verification chain from software to silicon."],
  ["5.", "Measurements of what limits a real device."],
], 14);
s.addNotes("The spec table is what we promised. Slide 'Specification summary' near the end checks each line.");

// ===================================================================== 3. Why hard
s = content("Introduction", "Introduction", "Why this problem is hard");
table(s, [
  ["Challenge", "What it means", "How we handled it"],
  ["Every brain is different", "Models that look good in one lab fall to 58–68 % on new people", "Test only on held-out people; one locked split"],
  ["Ratings are subjective", "Two people rate the same laser differently; ratings drift", "Balanced accuracy; per-user calibration measured"],
  ["Hidden shortcut", "Laser power alone predicts the rating almost as well as EEG", "Laser power kept out of the model; gap measured"],
  ["Lab data vs device", "Training data: 64 channels, hand-cleaned. A device has no human cleaner", "Costs of reference, ICA and raw input measured"],
  ["Needs a stimulus time", "The clearest signal is the response to a known stimulus", "Trigger tolerance and self-triggering measured"],
  ["Tiny signals", "Microvolt signals; one rounding change flipped feature codes", "Integer golden model; 20-bit input, 2⁻¹⁰ µV steps"],
], 0.55, 1.35, 12.2, [2.6, 5.0, 4.6], { fontSize: 14, rowH: 0.66 });
note(s, "Published 80–95 % results are mostly two-class, 23–48 people, and mostly not tested on new people (docs/literature_review.md).");
s.addNotes("This table is the reason our number looks lower than papers. Mari 2023: 73% in cross-validation, 68% and 60% on two new groups. qNOX clinical index: AUC 0.52-0.67 in independent testing.");

// ===================================================================== 4. Data and rules
s = content("Data and model", "Data and model", "Data and test rules");
table(s, [
  ["Item", "Value"],
  ["Source", "9 public OpenNeuro laser-pain EEG datasets (Zhao et al. 2025)"],
  ["People", "678"],
  ["Rated trials", "28,452 (one 0–10 rating per laser pulse)"],
  ["Epoch", "3 s at 1 kHz: 1 s before, 2 s after the stimulus"],
  ["Split (people)", "406 train  /  136 validation  /  136 test, per dataset"],
  ["Validation", "136 people, 5,722 trials (all numbers in this talk)"],
  ["Test split", "Never scored (kept for a final unbiased check)"],
], 0.55, 1.35, 6.9, [1.8, 5.1], { fontSize: 14, rowH: 0.52 });
panel(s, 7.75, 1.35, 5.0, 3.75, [
  ["Balanced accuracy:", "the mean of the three per-class recalls. Always answering 'Moderate' gives 43.7 % plain accuracy but only 33.3 % balanced."],
  ["Dataset-macro:", "balanced accuracy per dataset, then averaged. A model cannot score by spotting which dataset a trial came from."],
  ["Noise level:", "about ±0.7 points on this validation set, so differences under 1.5 points are treated as equal."],
  ["No leakage:", "feature choice, model settings and 8-bit ranges were fitted on training people only."],
], 14);
s.addNotes("The split was rebuilt on a second machine from the committed subject list and seed, and it reproduces 5,722 trials and 0.4384028364271686 exactly.");

// ===================================================================== 5. How the model converged
s = content("Data and model", "Data and model", "How the model was found");
const steps5 = [
  ["Started from the old RTL", "Features were alpha, beta and theta power, chosen to fit an early RTL design, not because they predict pain."],
  ["Hit a wall at ~45 %", "A memorisation test: 99.99 % on training trials, 40.4 % on new people. The features, not the model, were the problem."],
  ["Rebuilt the features", "Added the evoked response (N2, P2), delta and gamma power. 0.4596 → 0.4803 (pooled, model search stage)."],
  ["Checked the shortcut", "Laser power alone: 0.4758. EEG adds +1.88 points on top of it, so the EEG carries real information."],
  ["Chose 16 of 599 features", "Selected on training people only. A linear model came within noise of boosted trees and suits hardware."],
  ["Dropped 2 costly features", "Removing the AR features cost 0.73 points (inside noise) and removed a matrix solver from the chip."],
];
steps5.forEach(([h, b], i) => step(s, 0.55 + (i % 3) * 4.1, 1.35 + Math.floor(i / 3) * 2.6, 3.95, 2.45, i + 1, h, b));
s.addNotes("RESULTS.md has every experiment, including the failed ones (ordinal labels, per-subject normalisation, 14 electrodes, MVAR, single-dataset training).");

// ===================================================================== 6. Feature rebuild plot
s = content("Data and model", "Data and model", "The evoked response beat the bands the early hardware used");
fig(s, "feature_rebuild.png", 0.55, 1.3, 7.3, 5.2);
panel(s, 8.2, 1.35, 4.55, 3.5, [
  ["What changed:", "the early RTL computed only alpha, beta and theta power. The rebuilt features add the evoked response (N2, P2 peaks and windows), delta and gamma."],
  ["Result:", "32 evoked-response features alone (0.471) beat all 36 old band features (0.460)."],
  ["Lesson:", "the hardware had fixed the features too early. We now pick features by data first, then build the hardware."],
], 14);
s.addNotes("Pooled numbers from the model-search stage (RESULTS.md 'The one change that worked'). The deployed model's dataset-macro number is 0.4384.");

// ===================================================================== 7. Deployed model
s = content("Data and model", "Data and model", "The model on the chip: 16 features, one linear layer");
table(s, [
  ["Feature group", "Electrodes", "Count"],
  ["Evoked response: N2, P2, N2–P2, two window means, RMS", "Cz", "6"],
  ["Delta power (1–4 Hz)", "Cz (2 windows), C3, C4", "4"],
  ["Band ratios: delta/gamma, beta/delta", "Cz, C4", "3"],
  ["Theta power", "Cz", "1"],
  ["Delta coupling (correlation)", "C3 with C4", "1"],
  ["Hjorth mobility (signal shape)", "Cz", "1"],
], 0.55, 1.35, 7.2, [4.1, 2.2, 0.9], { fontSize: 13, rowH: 0.47 });
s.addText("12 of the 16 features use Cz alone.", { x: 0.55, y: 4.7, w: 7.2, h: 0.28, fontSize: 13, italic: true, color: T.muted, margin: 0, isTextBox: true });
panel(s, 8.05, 1.35, 4.7, 3.35, [
  ["Step 1:", "each feature is clipped to a range fitted on training people and turned into an 8-bit code (0–255)."],
  ["Step 2:", "logits = W·q + b, with W of size 3 × 16. Scaling is folded into W, so there is no normalisation stage."],
  ["Step 3:", "the largest logit gives the class. No softmax."],
  ["Accuracy:", "0.4384 on 136 unseen people. The float model with the same features: 0.4386."],
], 14);
stat(s, 0.55, 5.15, 3.5, 1.35, "0.4384", "Three grades, unseen people", "chance 0.333; +10.5 points");
stat(s, 4.25, 5.15, 3.5, 1.35, "0.6175", "Severe or not (≥ 7)", "same 16 features, 2-output head; not built");
s.addNotes("Feature list: outputs/deploy/deployment_model.json (three_class__no_mvar columns).");

// ===================================================================== 8. System architecture
s = content("Hardware", "Hardware", "System architecture: amplifier to ARM to FPGA");
fig(s, "system_diagram.png", 0.55, 1.25, 12.2, 4.3);
panel(s, 0.55, 5.6, 12.2, 0.95, [
  ["Split of work:", "the laptop only forwards raw samples. The ARM does what a product's processor would do (reference, filters, format). The FPGA does the fixed, exact classification."],
], 14);
s.addNotes("Live path verified on silicon with recorded raw EEG (145/145 results bit-exact, every sample hash-checked). The LSL bridge for the lab's eego amplifier passed against a simulated amplifier; the run with the real amplifier is pending lab time.");

// ===================================================================== 9. RTL schematic
s = content("Hardware", "Hardware", "RTL architecture of the classifier core");
fig(s, "rtl_schematic.png", 0.55, 1.2, 12.2, 5.4);
note(s, "All arithmetic is integer. One epoch: 2,000 samples after the trigger, then 2.31 M clock cycles (46 ms at 50 MHz). Bus widths in bits.", 6.68);
s.addNotes("One filter engine is reused 9 times per epoch (band x channel table in pain_classifier_top.v). The raw buffer keeps recording while the core processes, so no samples are lost.");

// ===================================================================== 10. Design choices
s = content("Hardware", "Hardware", "Design choices that keep the chip equal to the software");
const d10 = [
  ["Zero-phase filter in hardware", "Training used scipy sosfiltfilt. The core runs the filter forward, then backward, with the same 27-sample edge padding."],
  ["Balanced filter gain", "scipy puts the whole gain (7.7 × 10⁻⁹ for delta) in stage 1. Spreading it over 4 stages keeps every stage in range."],
  ["No log, divide or sqrt", "Each feature is a ratio A/B, so 'feature ≥ threshold' becomes A·2⁴⁰ ≥ C·B. 8 binary-search steps give the code."],
  ["Slow, wide, cheap maths", "46 ms of work in a 2 s window, so 72 × 72-bit products use shift-and-add, not DSP blocks (10 DSPs in total)."],
  ["Input precision by test", "At 2⁻⁶ µV steps, rounding flipped gamma codes. At 2⁻¹⁰ µV, filter error is 100 × below one code step."],
  ["One filter, nine runs", "A table of 9 (band, channel) runs reuses one filter engine with one multiplier."],
];
d10.forEach(([h, b], i) => step(s, 0.55 + (i % 3) * 4.1, 1.35 + Math.floor(i / 3) * 2.6, 3.95, 2.45, i + 1, h, b));
s.addNotes("RTL_REPORT.md sections 4-5. Plain Verilog-2005, synchronous reset, no latches.");

// ===================================================================== 11. Verification
s = content("Hardware", "Verification", "Verification: the chip gives the software's answer");
table(s, [
  ["Level", "What was compared", "Scope", "Result"],
  ["Float software → integer golden model", "class, 8-bit codes", "5,722 trials, 136 people", "class 100 % equal; 99.8 % of codes equal"],
  ["Golden → RTL (Icarus)", "16 A/B pairs, codes, logits, class", "10 epochs incl. stress and all-zero", "10 / 10 bit-exact"],
  ["Golden → AXI wrapper", "same, through AXI writes only", "10 epochs + back-to-back", "10 / 10 bit-exact"],
  ["Golden → synthesised and routed netlists", "same", "10 epochs", "10 / 10 exact"],
  ["Golden → silicon (Zybo Z7-10)", "class, 3 logits, 16 codes", "all 5,722 trials, run twice", "5,722 / 5,722 bit-exact"],
  ["Python → ARM preprocessing on silicon", "every output sample (hash), results", "2 raw recordings, 1.99 M frames", "145 / 145 results; hash equal"],
], 0.55, 1.35, 12.2, [3.6, 3.0, 2.9, 2.7], { fontSize: 13, rowH: 0.55,
  style: (i, j) => (j === 3 ? { bold: true, color: T.forest } : null) });
panel(s, 0.55, 5.4, 12.2, 0.95, [
  ["Contract:", "the integer golden model (hw_golden.py) is the reference. Software is checked against it on every validation trial, and the RTL, netlists and chip are checked against it bit for bit."],
], 14);
s.addNotes("Board accuracy is 0.4395, not 0.4384: two datasets put the stimulus at 1.1 s and the bitstream keeps 1.0 s before the trigger, so 543 trials get 100 padded samples and 6 change class. The board matched its golden expectation on every trial.");

// ===================================================================== 12. Implementation
s = content("Results", "Results", "Implementation on the Zynq-7010");
stat(s, 0.55, 1.35, 2.9, 1.35, "5,323", "LUTs (30.2 %)", "of 17,600");
stat(s, 3.65, 1.35, 2.9, 1.35, "22.5", "BRAM36 tiles", "of 60; 10 of 80 DSPs");
stat(s, 6.75, 1.35, 2.9, 1.35, "+7.28 ns", "Slack at 50 MHz", "about 78 MHz possible");
stat(s, 9.85, 1.35, 2.9, 1.35, "46 ms", "Processing time", "2.31 M cycles per epoch");
table(s, [
  ["Metric", "Core (out of context)", "Full system: ARM + AXI + core"],
  ["Slice LUT (of 17,600)", "5,323 (30.2 %)", "5,958 (33.9 %)"],
  ["Slice FF (of 35,200)", "5,031 (14.3 %)", "5,722 (16.3 %)"],
  ["BRAM36 (of 60) / DSP48 (of 80)", "22.5 / 10", "22.5 / 10"],
  ["Worst slack at 50 MHz", "+7.279 ns", "+7.024 ns"],
  ["Power (Vivado estimate)", "0.148 W (0.057 dynamic)", "1.576 W (ARM dominates)"],
  ["Latches / DRC", "0 latches", "DRC clean"],
], 0.55, 3.0, 7.9, [2.9, 2.4, 2.6], { fontSize: 13, rowH: 0.47 });
panel(s, 8.75, 3.0, 4.0, 3.29, [
  ["Real-time need:", "about 5 MHz is enough. 50 MHz leaves 10 × margin."],
  ["Energy:", "about 6.8 mJ per decision (0.148 W × 46 ms, estimate)."],
  ["Why an FPGA:", "fixed latency, exact match with the trained model, low power next to the amplifier."],
], 14);
s.addNotes("Vivado 2024.2, xc7z010clg400-1 (reports/SUMMARY.md, reports/bd/). On-board power not yet measured (needs a USB power meter).");

// ===================================================================== 13. ILA
s = content("Results", "Results on the board", "ILA capture: the classifier finishing on the chip");
const ilaPng = path.join(FIG, "ila_classify.png");
if (fs.existsSync(ilaPng)) {
  fig(s, "ila_classify.png", 0.55, 1.25, 8.2, 5.35);
} else {
  s.addShape(pres.shapes.RECTANGLE, { x: 0.55, y: 1.3, w: 8.2, h: 5.2, fill: { color: T.zebra }, line: { color: T.hairline, width: 1, dashType: "dash" } });
  s.addText("ILA capture goes here (run scripts/hardware/ila_capture.sh with the board connected)", { x: 0.8, y: 3.4, w: 7.7, h: 0.8, fontSize: 16, color: T.muted, align: "center", margin: 0, isTextBox: true });
}
const ilaInfo = fs.existsSync(path.join(REPO, "outputs", "ila", "ila_summary.json")) ? J("outputs/ila/ila_summary.json") : null;
panel(s, 9.05, 1.3, 3.7, 3.75, ilaInfo ? ilaInfo.panel : [
  ["What it is:", "an Integrated Logic Analyzer added to the routed design. It records internal signals at 50 MHz on the chip."],
  ["Signals:", "sequencer state, classifier index and accumulator, logits, class, result pulse, cycle counter."],
  ["Trigger:", "the result pulse; the window shows the 48 multiply-accumulate steps before it."],
], 13);
s.addNotes("ILA build: vivado/build_ila.tcl (RTL unchanged; probes added to the synthesized netlist, 50 MHz met with +6.9 ns slack). Capture: scripts/hardware/ila_capture.sh, on the original Zybo (50 MHz PS clock: its own PS init and app build). The .ila files in outputs/ila open in the Vivado GUI (read_hw_ila_data, display_hw_ila_data).");

// ===================================================================== 13b. ILA timeline
s = content("Results", "Results on the board", "ILA timeline: one full epoch measured on the chip");
fig(s, "ila_timeline.png", 0.55, 1.25, 12.2, 3.6);
const ilaS = ilaInfo || {};
stat(s, 0.55, 5.05, 2.9, 1.35, (ilaS.processing_ms_from_first_filter_to_result || 46.111).toFixed(3) + " ms", "Epoch processing", "first filter run to result");
stat(s, 3.65, 5.05, 2.9, 1.35, "9 × 5.1 ms", "Filter + scan runs", "one shared filter engine");
stat(s, 6.75, 5.05, 2.9, 1.35, "0.20 ms", "Quantizer", "16 features × 8 search steps");
stat(s, 9.85, 5.05, 2.9, 1.35, "3 µs", "Classifier", "48 multiply-accumulates");
s.addNotes("Captured with storage qualification: the ILA stores a sample only at a stage-start pulse, with the on-chip cycle counter. 46.111 ms equals the latency register and simulation (2,305,544 cycles).");

// ===================================================================== 14. Board results
s = content("Results", "Results on the board", "Results on the Zybo Z7-10");
const b14 = [
  ["5,722 / 5,722", "Trials bit-exact on silicon", "all 136 validation people; two full runs, 0 mismatches"],
  ["46.1 ms", "On-chip processing time", "2,304,948–2,305,544 cycles; equal to simulation"],
  ["0.4395", "Accuracy measured on the board", "equals its golden value; 0.4384 on native epochs"],
  ["145 / 145", "Live results with ARM preprocessing", "raw 63–64-channel recordings; every sample hash-checked"],
  ["1,000 fps", "Real-time streaming", "results 47–74 ms after the window; 0 UART overruns"],
  ["2 ×", "Faster than real time", "2,012–2,078 frames/s at 4 Mbaud (link is the limit)"],
];
b14.forEach(([v, l, sub], i) => stat(s, 0.55 + (i % 3) * 4.1, 1.35 + Math.floor(i / 3) * 1.75, 3.95, 1.55, v, l, sub, i === 0 ? T.forest : T.navy700));
panel(s, 0.55, 4.95, 12.2, 1.1, [
  ["Bring-up problems solved:", "the first board was dead on arrival, so everything possible was verified without it. On the replacement, the JTAG server re-armed a reset-vector catch that froze our startup code; the fix was to jump past the vector area and reset the system before PS initialisation."],
], 14);
s.addNotes("reports/board/, outputs/hil_fullset/hil_fullset_board.json, docs/board_bringup.md.");

// ===================================================================== 15. Comparison
s = content("Results", "Results", "Comparison with published work");
table(s, [
  ["Study", "Stimulus", "People", "Classes", "Test protocol", "Result"],
  ["This work", "Laser", "678 (136 unseen)", "3", "held-out people, balanced, per dataset", "0.4384"],
  ["Huang 2013", "Laser", "not stated", "2", "within / across people", "86.3 % / 80.3 %"],
  ["Vijayakumar 2017", "Tonic heat", "25", "10 / 2", "leave-one-person-out", "89.5 % / 95.3 %"],
  ["Mari 2023", "Pressure", "25 + 15", "2", "cross-validation → new groups", "73.2 % → 68.3 / 60.4 %"],
  ["Mari 2026", "Pressure", "40 + 51 + 25", "2", "internal → new groups", "64 % → 58 %"],
  ["Kong 2025 (qNOX)", "Clinical", "83", "2", "independent validation", "AUC 0.52–0.67"],
], 0.55, 1.35, 12.2, [2.3, 1.4, 1.9, 1.1, 3.4, 2.1], { fontSize: 13, rowH: 0.5,
  style: (i) => (i === 1 ? { bold: true, fill: "E8EEF5" } : null) });
panel(s, 0.55, 5.0, 5.95, 1.15, [["Pain EEG in hardware:", "no FPGA or ASIC pain classifier was found in the literature review. EEG hardware exists for seizures, emotion and anaesthesia depth."]], 14);
panel(s, 6.8, 5.0, 5.95, 1.15, [["Reading the table:", "two-class studies on new people fall to 58–68 %. Ours is three-class on new people, so its chance level is 33 %, not 50 %."]], 14);
s.addNotes("docs/literature_review.md; FT = full text read, AB = abstract only (Huang, Mari 2026, Kong are abstract-level).");

// ===================================================================== 16. Trigger / continuous
s = content("Toward a device", "Toward a real device", "Can the device run without an exact stimulus time?");
fig(s, "trigger_tolerance.png", 0.55, 1.25, 7.6, 5.3);
const lt = J("outputs/learned_trigger/learned_trigger.json").variants.features16.gate3["fa_target_1.0_per_min_tol_50ms"].hit_rate;
panel(s, 8.45, 1.3, 4.3, 3.9, [
  ["Streaming filters:", "no measurable cost once the windows allow for the filter delay (0.4368 vs 0.4384)."],
  ["Trigger timing:", "the marker may be about 50 ms early or 100 ms late."],
  ["Finding the stimulus from EEG alone:", `not yet. A learned detector on sliding windows finds ${(lt * 100).toFixed(1)} % of stimuli at 1 false alarm per minute (template matcher: 12.0 %).`],
  ["So:", "today the device needs a stimulus marker, which any controlled stimulator provides."],
], 13.5);
s.addNotes("RESULTS.md 'Toward a continuous device' and 'Sliding windows with a learned detector'. The detector separates stimulus windows from quiet EEG (AUC 0.81) but cannot time them (AUC 0.69 against misaligned windows).");

// ===================================================================== 17. Calibration
s = content("Toward a device", "Toward a real device", "Twenty calibration stimuli help; more data does not");
fig(s, "calibration.png", 0.55, 1.25, 7.6, 5.3);
const lc = J("outputs/learning_curve/learning_curve.json").curve.linear16.points_per_doubling;
panel(s, 8.45, 1.3, 4.3, 3.9, [
  ["Calibration:", "3 bias values fitted on a person's first 20 rated stimuli: 0.4589 → 0.5256 (+7.2 points, 95 % CI +2.3 to +13.5; 111 people)."],
  ["Best setup:", "EEG + stimulator setting + calibration: 0.5485 (three grades), 0.7012 (severe or not)."],
  ["More data:", `the chip's model gains only +${lc} points per doubling of training people.`],
  ["Averaging stimuli:", "hurts (0.4384 → 0.3489 over 10). EEG follows changes within a person, not the person's level."],
], 13.5);
s.addNotes("outputs/multi_event/multi_event.json and outputs/learning_curve/. On the device, calibration = 3 writable bias registers and a 4-18 minute calibration run.");

// ===================================================================== 18. Ongoing pain
s = content("Toward a device", "Toward a real device", "Ongoing pain: weak but real tracking within a person");
fig(s, "continuous_pain.png", 0.55, 1.25, 7.6, 5.0);
panel(s, 8.45, 1.3, 4.3, 3.9, [
  ["Data:", "OpenNeuro ds008349, 124 adults, sustained heat at 3 levels for 500 s, continuous pain slider, 63-channel EEG."],
  ["Result (31 new people):", "median r 0.21 over time; right direction at 71 % of heat changes; beats a clock-only model (p = 0.003)."],
  ["Limit:", "cannot tell who hurts more (between-person r ≈ 0), so absolute levels need calibration."],
  ["Fake triggers:", "running the laser model every 1.5 s gives no relation to pain (r 0.017)."],
], 13.5);
note(s, "The heat order was the same for everyone, so every test is compared with a model that only knows the time.", 6.35);
s.addNotes("RESULTS.md 'Can EEG track ongoing pain continuously?'. Split fixed before any result (92 dev / 31 held-out).");

// ===================================================================== 19. Spec summary
s = content("Summary", "Summary", "Specification summary");
const ok = (i, j, c) => (j === 2 && /^(Met|Yes)/.test(c) ? { bold: true, color: T.forest } : (j === 2 && /^(Open|No|Partly)/.test(c) ? { bold: true, color: T.burgundy } : null));
table(s, [
  ["Specification", "Target", "Status", "Achieved"],
  ["Three-grade accuracy, unseen people", "clearly above 0.333", "Met", "0.4384 (+10.5 points); 0.5256 with calibration"],
  ["Chip equals software", "bit-exact", "Met", "5,722 / 5,722 trials on silicon"],
  ["Latency after the response window", "< 1 s", "Met", "46 ms on chip; result seen 47–74 ms after the window"],
  ["Fits a Zynq-7010", "yes", "Met", "30 % LUTs, 22.5 / 60 BRAM, 10 / 80 DSP, +7.3 ns slack"],
  ["Real-time live path", "1 kHz", "Met", "1,000 frames/s, 145 / 145 results, 0 overruns"],
  ["Works without a stimulus marker", "self-triggering", "Open", "detector finds 18 % of stimuli (research problem)"],
  ["Power measured on the board", "measured", "Open", "0.148 W Vivado estimate only"],
  ["Run with the lab amplifier", "live person", "Open", "bridge passes with a simulated amplifier"],
], 0.55, 1.35, 12.2, [3.6, 2.0, 1.1, 5.5], { fontSize: 13.5, rowH: 0.56, style: ok });
s.addNotes("Met rows in green, open points in burgundy, as in the blueprint.");

// ===================================================================== 20. Future work
s = content("Summary", "Future work", "Where the product goes next");
table(s, [
  ["Branch", "Starting point (measured)", "Next step"],
  ["On-device calibration", "+7.2 points from 3 bias values", "Make the 3 bias registers writable; 20-stimulus routine on the ARM"],
  ["Streaming core", "Causal filters cost nothing", "Forward-only filter, no epoch buffer; result 1.1 s after the stimulus"],
  ["Trigger-free detection", "18 % with 3 channels", "Full-cap spatial filters on the ARM, which already sees all channels"],
  ["Continuous pain index", "r ≈ 0.2 within a person", "Band power on sliding windows with per-user calibration"],
  ["Own analog front end", "Design only (ADS1299)", "Battery power, galvanic isolation and a safety case first"],
  ["Linux on the Zynq", "Laptop forwards LSL today", "Receive LSL directly over Ethernet: no laptop"],
], 0.55, 1.35, 12.2, [2.6, 3.3, 6.3], { fontSize: 14, rowH: 0.62 });
s.addNotes("Each branch starts from a measured result in the report (section 12).");

// ===================================================================== 21. What we learned
s = content("Summary", "Reflection", "What this project taught us");
const d21 = [
  ["Measure before believing", "One memorisation test saved weeks. Failed experiments were kept so they are not repeated."],
  ["Report the honest number", "Unseen people, balanced accuracy, the laser shortcut measured. A lower number that holds up."],
  ["One contract, whole stack", "Signal processing, ML, RTL, embedded C and a board, all held to one golden model."],
  ["Plan for hardware failure", "A dead board and a debugger trap. Board-free verification kept the schedule."],
];
d21.forEach(([h, b], i) => step(s, 0.55 + (i % 2) * 6.17, 1.35 + Math.floor(i / 2) * 2.1, 6.03, 1.9, i + 1, h, b));
s.addNotes("DRAFT: rewrite in your own words.");

// ===================================================================== 22. Conclusion
s = pres.addSlide({ masterName: "DARK", sectionTitle: "Summary" });
s.addText("Conclusion", { placeholder: "title" });
const concl = [
  ["A pain classifier on a small FPGA", "0.4384 balanced accuracy on 136 unseen people (chance 0.333), from three electrodes, with 30 % of a Zynq-7010."],
  ["Proven equal to the software", "5,722 / 5,722 validation trials bit-exact on silicon; real-time live path with ARM preprocessing."],
  ["A measured map of the device problem", "Calibration +7.2 points; streaming filters free; ongoing pain trackable within a person (r ≈ 0.2)."],
  ["Open points", "Stimulus detection from EEG alone (18 %), board power measurement, and a run with the lab amplifier."],
];
concl.forEach(([h, b], i) => {
  const y = 1.75 + i * 1.22, open = i === 3;
  s.addShape(pres.shapes.OVAL, { x: 0.75, y, w: 0.52, h: 0.52, fill: { color: open ? T.burgDark : T.steel }, line: { color: open ? T.burgDark : T.steel } });
  s.addText(String(i + 1), { x: 0.75, y, w: 0.52, h: 0.52, align: "center", valign: "middle", fontSize: 16, bold: true, color: T.white, margin: 0, isTextBox: true });
  s.addText(h, { x: 1.55, y: y - 0.04, w: 11, h: 0.4, fontFace: "Cambria", fontSize: 20, bold: true, color: T.white, margin: 0, isTextBox: true });
  s.addText(b, { x: 1.55, y: y + 0.4, w: 11, h: 0.5, fontSize: 15, color: T.ice, margin: 0, valign: "top", isTextBox: true });
});
s.addText("Thank you. Questions?", { x: 0.75, y: 6.6, w: 8, h: 0.45, fontFace: "Cambria", fontSize: 20, bold: true, color: T.white, margin: 0, isTextBox: true });

// ===================================================================== Backup
s = content("Backup", "Backup", "Learning curve: the chip's model is saturated");
fig(s, "learning_curve.png", 0.55, 1.25, 7.6, 5.3);
panel(s, 8.45, 1.3, 4.3, 2.75, [
  ["Method:", "whole people removed from training (6 seeds), same 136 validation people."],
  ["Linear (on the chip):", `+${lc} points per doubling.`],
  ["Boosted trees:", "about +1.3 to +1.4 points per doubling."],
  ["Reading:", "more laser data of the same kind would not move the device model."],
], 14);

s = content("Backup", "Backup", "Cost of a device's simpler preprocessing");
table(s, [
  ["Change from the lab pipeline", "Accuracy", "Reading"],
  ["Lab pipeline (reference)", "0.4384", "average reference + hand-marked ICA"],
  ["No ICA cleaning", "0.4280", "−1.0, inside noise"],
  ["Automatic ICA (ICLabel), live-style", "0.4427–0.4460", "inside noise"],
  ["Three electrodes + mastoid reference, shipped model", "0.4051", "−3.3 points"],
  ["Same, head and ranges refit (ROM-only change)", "0.4438", "recovered"],
  ["ARM chain on raw recordings (840 trials)", "0.4545 vs 0.4373", "roughly on par with lab epochs"],
], 0.55, 1.35, 12.2, [5.4, 2.4, 4.4], { fontSize: 14, rowH: 0.6 });
note(s, "Sources: outputs/ica_cleaning, outputs/reference_mismatch, outputs/arm_chain (report section 10.3).", 5.8);

s = content("Backup", "Backup", "Live demo: safety and what it shows");
panel(s, 0.55, 1.35, 5.95, 3.0, [
  ["Amplifier:", "ANT Neuro eego (EE-225), a certified medical amplifier with an electrically separated USB port."],
  ["No electrical path:", "the laptop and the Zybo only receive data over the network."],
  ["Ethics:", "recording stays within the lab's approval; any stimulus must be one the approval covers."],
], 15);
panel(s, 6.8, 1.35, 5.95, 3.4, [
  ["It shows:", "a real person's EEG through the board in real time, ARM preprocessing and FPGA classification, checked exactly at the end (sample hash and every result = golden model)."],
  ["It does not show:", "a calibrated pain grade without a laser stimulus. We say so on the screen."],
  ["Bridge:", "lsl_bridge.py passed with a simulated amplifier: 3 / 3 results bit-exact, markers within −4 to +2 ms."],
], 15);

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
