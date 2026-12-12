# A bit-exact FPGA classifier for cross-subject EEG pain intensity

*Final report, December 2026. G Sai Vamshi (B23263) and MSS Harshitha (B23272); faculty mentor Dr. Shubajit Roy Chowdhury; School of Computing and Electrical Engineering (SCEE), IIT Mandi. The Word version (`docs/report/report.docx`) is generated from this file
by `scripts/report/build_docx.py`. Every number carries its repo source in brackets; nothing is quoted
from memory.*

---

## Abstract

Pain is reported, not measured. This project builds the classification core of an EEG pain
monitor on an FPGA and measures, honestly, how far such a device can go. A model trained on nine
public laser-pain EEG datasets (678 people, 28,452 rated trials) classifies pain into three grades
from three scalp electrodes (Cz, C3, C4). On 136 people it never saw, it scores **0.4384**
dataset-macro balanced accuracy against 0.3333 chance. The same model runs on a Zynq-7010 (Zybo
Z7-10) with **bit-exact equivalence**: the chip agreed with the integer reference model on all
5,722 validation trials, and the integer model agrees with the float software on the class of every
trial. The core uses 30% of the device's logic, needs 46 ms per decision at 50 MHz, and has no
log, divide or floating-point unit. A live path (raw amplifier frames → ARM preprocessing → FPGA)
runs in real time on silicon with every preprocessed sample hash-checked.

The project then measured what limits a real-time pain device. Per-user calibration with
20 stimuli is the largest lever (+7.2 points three-class, paired 95% CI +2.3 to +13.5). More data
of the same kind does not move the device's model, and the EEG tracks pain changes within a person
but not a person's overall level. Causal (streaming) filtering costs nothing measurable. Finding the
stimulus from the EEG alone failed with the detectors tried. On a separate dataset of sustained heat
with continuous ratings (ds008349), EEG followed ongoing pain within a person weakly but beyond a
clock (median r 0.21 in 31 new people). These results define the open research problems that the
future-work branches address.

## 1. Introduction and motivation

Pain is reported, not measured. Patients who can't communicate (anaesthetised, sedated, very
young, cognitively impaired) can't report it, and the reports of patients who can are hard
to compare between people. Scalp EEG responds to painful stimuli within a few hundred
milliseconds; for laser stimuli this is the N2–P2 vertex complex. That makes EEG a candidate
signal for an objective pain-intensity readout and, eventually, for a pain neurofeedback device
that gives the measured state back to the user.

A device like that has to run where the electrodes are: low power, fixed latency, no cloud, and
no floating-point workstation. This project builds the classification core for such a device on
an FPGA (Xilinx Zynq-7010, `xc7z010clg400-1`, Digilent Zybo Z7-10) and asks two questions:

1. How well can pain intensity in three grades (Low < 4, Moderate 4 to < 7, High ≥ 7 on the
   0–10 rating) be predicted from three scalp electrodes (Cz, C3, C4) **in people the model has
   never seen**?
2. Can that exact model be put in hardware with **provable equivalence**, so the accuracy
   measured in software is the accuracy of the chip?

The answers are: 0.4384 dataset-macro balanced accuracy on 136 unseen subjects, against
0.3333 chance [`outputs/deploy/rtl_golden_validation.json`]; and yes. Float software and the
integer golden model agree on the class of every validation trial (identical accuracy), and the
golden model, RTL, netlist and **silicon** agree bit for bit: all 5,722 validation trials were
streamed through the Zybo Z7-10 with zero mismatches (§6, §8).

**Contributions** (each phrased as far as the literature review supports, §2):
- To our knowledge, the first held-out-subject classification benchmark on the 678-participant
  laser-evoked EEG dataset of Zhao et al. 2025 [`docs/literature_review.md` §2].
- To our knowledge, the first FPGA/ASIC implementation of EEG-based pain-intensity
  classification; we found none [`docs/literature_review.md` §1, §4].
- A **verified equivalence chain**: float → integer golden is **class-exact** on all 5,722
  validation trials (identical accuracy; 99.80% of 8-bit codes identical, the rest off by one).
  Golden → RTL → post-synthesis and post-implementation netlists is **bit-exact** on every
  committed test epoch, and golden → **silicon** is bit-exact on **all 5,722 validation trials**
  (class, 3 logits, 16 codes per trial).
- A quantizer with **no log, divide or square-root unit** (threshold search `A·2^40 ≥ C_k·B`,
  one exact integer square root), and **zero-phase `filtfilt` in hardware** that matches scipy's
  `sosfiltfilt` including its edge handling [`RTL_REPORT.md` §4].
- An honest protocol: subject-disjoint split, balanced accuracy, dataset-macro averaging, and a
  measured stimulus-intensity confound (§3.4).
- A **live path on silicon**: raw multichannel frames → integer preprocessing on the Zynq's ARM →
  the FPGA core, real time at 1 kHz, every sample hash-checked (§8), and a Lab Streaming Layer
  bridge for the lab's ANT Neuro eego amplifier (§11.4).
- **Measured answers to the device questions** (§11): which accuracy levers work (calibration) and
  which don't (more data, averaging); whether streaming filters and a continuous device are
  possible; and whether EEG can follow ongoing pain at all (ds008349).

### 1.1 How the project evolved

The project changed direction several times. Each change came from a measurement, and the dates are
from the repository history:

| when (2026) | stage | what changed the plan |
|---|---|---|
| Jun–Jul | Threshold-based RTL; alpha/beta/theta features; an LSTM on one dataset (ds005285) | The features were chosen to fit an early RTL, not because they predict pain |
| Aug | Pipeline scaled from 1 to 9 datasets, 678 people; memorisation test (99.99% training, 40.4% validation) | The feature set, not the model, was the problem. Rebuilding with evoked-potential, delta and gamma features gave +2.7 points |
| Aug | The uncomfortable result: laser power alone predicts pain about as well as the EEG | The protocol was made confound-aware; three pivots tested (severe detection, per-user head, fixed 16-feature extractor) |
| Nov 1–6 | 16-feature linear model frozen; no-MVAR RTL written and verified bit-exact in simulation | Recurrent model and AR solver dropped for hardware cost at no measurable accuracy loss |
| Nov 16–19 | Synthesis, netlist simulation, AXI wrapper, literature review; first Zybo board dead on arrival | Board-free verification pushed as far as possible while waiting for a replacement |
| Nov 19–20 | Replacement board: 10/10 epochs, then 5,722/5,722 trials bit-exact on silicon; reference and ICA costs measured; live preprocessing moved onto the ARM and verified on silicon | The chip works; the product path is amplifier → ARM → FPGA |
| Nov 21 | Deadline extended; continuous-device gates, accuracy levers, data survey, ds008349 | The question shifted from "does the chip work" to "what limits a real device" |
| Nov 26–27 | Lab amplifier identified (ANT Neuro eego); LSL bridge built; fake-trigger idea tested and rejected | Live demo path ready, pending lab time |

## 2. Literature review and gap

Full review with verification levels in `docs/literature_review.md`; BibTeX in
`docs/references.bib`. Summary:

**Software EEG pain decoding.** A systematic review of 44 studies reports best-model accuracies
of 62–100% for pain intensity (Mari et al. 2022, abstract) [review §3b]. Almost all are binary or
few-class, use 10–50 subjects, and evaluate with within-dataset cross-validation. Only about 9%
of machine-learning neuroimaging pain papers test on an independent cohort (van der Miesen et al.
2019, abstract) [review §3b]. When models are tested on new people, accuracy drops: Mari et al.
2023 report 73.18% in cross-validation, then 68.32% and 60.42% on two external sets (binary,
full text) [review §3a]. Mari et al. 2026 report 64% → 58% binary, and regression that did not
beat a dummy mean predictor (abstract) [review §3a].

The closest prior work to ours uses laser or evoked stimuli with a cross-subject protocol, and is
binary: Huang et al. 2013 report 86.3% within and 80.3% cross-individual (abstract); Schulz et al.
2012 report 83% (abstract) [review §3a]. Vijayakumar et al. 2017 report 89.45 ± 1.05% balanced
accuracy for 10 pain levels with leave-one-subject-out on 25 subjects (tonic thermal pain; full
text) [review §3a]. Misra et al. 2017's 89.58% is best-of-grid with a leave-one-out that is not
subject-disjoint (full text) [review §3a].

**Commercial EEG nociception index.** In independent validation on 83 patients, qNOX
discriminated noxious from non-noxious stimuli with AUC 0.52–0.67 (Kong et al. 2025, abstract)
[review §3c].

**EEG and biosignal classifiers in hardware.** FPGA/ASIC work targets epilepsy (Rizal et al.
2022, Zynq XC7Z030, 90.74% on Bonn; Wang, Shi, Choy 2018, XC7Z020, 380 mW, 313 µs), anaesthesia
depth (Chowdhury et al. 2022), emotion (BioCNN, Spartan-6) and neurofeedback filtering (CLINK,
Zynq-7030, 0.8 W) [review §4]. None of these reports bit-exact equivalence between the software
model and the RTL; most report on-FPGA accuracy from a small set of vectors [review §4 notes].

**Gap** [review §6]. High pain-decoding accuracies come from small within-dataset studies and do
not transfer to new people. EEG hardware exists for other tasks. We found no hardware
implementation of pain-intensity classification. The largest public laser-evoked EEG dataset has,
to our knowledge, no published held-out-subject classification benchmark. Zhuang et al. 2026
model ratings in-sample on N = 936 from the same lab, and report no held-out accuracy in the
abstract [review §2].

**Open verification items** (paywalled full texts): N for Huang 2013, Schulz 2012's N from the
original, the validation unit of the cold-pressor studies, and the Zhuang 2026 full text
[review §7]. The rows that depend on them are marked AB (abstract only) in the review.

## 3. Dataset and evaluation protocol

### 3.1 Data
Nine OpenNeuro laser-pain EEG datasets (ds005280, ds005284, ds005285, ds005286, ds005289,
ds005291, ds005292, ds005293, ds005473) from the Zhao et al. 2025 cohort: **678 participants and
28,452 trials**, each with a single-trial 0–10 pain rating [`RESULTS.md` header;
`outputs/all9_full/all9_qc.json`]. We use the lab's average-re-referenced, ICA-cleaned
derivatives (`derivatives/rerefer/*.set`). Epochs are 3 s at 1 kHz. Stimulus onset is at 1.0 s
in seven datasets and 1.1 s in ds005286 and ds005291 (`pre_stim_s` in
`scripts/preprocessing/dataset_registry.py`).

Labels: Low (rating < 4), Moderate (4 to < 7), High (≥ 7), from the lab's rating-scale anchors
(`bin_rating` in `scripts/preprocessing/feature_extraction.py`).

### 3.2 Split
One locked subject split, drawn per dataset (60/20/20 of each dataset's subjects; seed 20260725,
`train_lstm.subject_split` defaults). The split was reproduced exactly from the committed subject
list [`scripts/hardware/val_split.py`; field-for-field match in
`outputs/deploy/rtl_golden_validation_ubuntu.json`]. No subject appears in two splits. All model
selection (feature pool size, hyperparameters, quantizer bounds) used training subjects only,
with subject-grouped CV. The test split has never been scored [`RESULTS.md` header;
`winning_config.py` docstring].
Validation: **136 subjects, 5,722 trials** [`outputs/deploy/rtl_golden_validation.json`].

### 3.3 Metric
**Balanced accuracy** (mean per-class recall), because the classes are uneven: always answering
"Moderate" scores 43.7% plain accuracy but 33.3% balanced [`RESULTS.md` header].
**Dataset-macro**: balanced accuracy per dataset, then averaged over datasets, so that a model
can't score by recognising which dataset (and so which class mix) a trial came from
[`winning_config.py`, `dataset_macro`]. The noise floor on this validation set is about
±0.7 points, so differences under about 1.5 points are not real [`RESULTS.md`].

### 3.4 A confound measured, not hidden
A single number describing the laser setting predicts pain (0.4758 balanced) better than the
original 36 EEG features (0.4596). The rebuilt rich EEG features reach 0.4803, and EEG adds
+1.88 points on top of laser power (0.4946) [`RESULTS.md`, "The uncomfortable result"]. In
ds005280, two trigger codes with identical laser energies differ by 1.5 points in mean rating
(4.34 vs 5.89), an effect no EEG feature can predict [same section]. The deployed model never
uses laser power as an input.

## 4. Model and feature selection

Summary of `RESULTS.md`; the full experiment log, including negative results, stays there.

- **Diagnosis.** An unregularized gradient-boosting model reached 99.99% training and 40.4%
  validation accuracy: the early features separated training trials perfectly but transferred
  almost nothing to new people. The problem was the feature set, not the model [`RESULTS.md`,
  "The diagnosis"].
- **The change that worked.** Replacing alpha/beta/theta relative power (inherited from an
  earlier RTL) with evoked-potential, delta and gamma features: 0.4596 → 0.4803. 32
  evoked-potential columns alone (0.4711) beat all 36 alpha/beta/theta columns [`RESULTS.md`].
- **Changes that did not work**, kept so they aren't repeated: ordinal labels, per-subject
  normalization, 14 electrodes instead of 4, MVAR connectivity, single-dataset training
  [`RESULTS.md`, "Seven changes were tested"].
- **The deployed model** (`three_class__no_mvar`): 16 hand-defined scalar features from Cz, C3
  and C4 (band powers, N2/P2 amplitudes and window means, ERP RMS, delta coupling, Hjorth
  mobility; listed in `RTL_REPORT.md` §2), each clipped to 8-bit bounds fitted on training rows,
  then `logits = W_eff·q + b_eff` (3×16 weights + 3 biases), then argmax. No softmax, no
  standardization stage (folded into the weights), not recurrent [`FPGA_DEPLOYMENT.md`].
- **Why no-MVAR.** The best float model with two autoregressive (MVAR) columns scores 0.4459. The
  same linear head without them scores 0.4386, a 0.73-point cost, inside the ~1.5-point
  threshold for a real difference, and dropping them removes a per-trial least-squares solver from the hardware
  [`FPGA_DEPLOYMENT.md`, "On dropping the AR solver"]. **The built design is no-MVAR; its
  accuracy is 0.4384** (8-bit, integer) [`rtl_golden_validation.json`].
- **Easier framings** (not built; for comparison with binary literature): severe vs not (rating ≥
  7) 0.6175 dataset-macro with a two-output linear head on the same 16 features (hardware path)
  [`outputs/multi_event/multi_event.json`]; 0.6039 with tuned gradient boosting on 8 columns; low
  vs high with Moderate dropped 0.6994 dataset-macro on 55% of trials [`RESULTS.md`, Pivot 1].
- **Per-user calibration** (off-device): bias-only calibration (3 numbers per user, fitted on that
  person's first 20 rated stimuli) raises three-class accuracy from 0.4589 to 0.5256 on all 111
  eligible validation subjects (paired +7.2 points, 95% CI +2.3 to +13.5) (§11.1)
  [`outputs/multi_event/multi_event.json`].

| Model | Three-class dataset-macro balanced | Source |
|---|---|---|
| Chance | 0.3333 | — |
| **Hardware (integer golden = RTL), no-MVAR, 8-bit** | **0.4384** | `rtl_golden_validation.json` |
| Float model, same 16 features | 0.4386 | `FPGA_DEPLOYMENT.md` |
| Best float with AR columns (not built) | 0.4459 | `FPGA_DEPLOYMENT.md` |

## 5. Hardware architecture

Full specification in `RTL_REPORT.md` §2–6 and `hardware.html`. Inputs are Cz/C3/C4 at 1 kHz
(signed 20-bit, LSB 2⁻¹⁰ µV) and a stimulus trigger. Outputs are the class, 3 logits and 16
feature codes.

```
samples ─▶ 4096×60 b ring RAM ─▶ filtfilt_engine (4 DF2T biquads, 1 multiplier, fwd→reverse)
              │ trigger: keep 1 s pre / 2 s post        │ 9 runs: (band, channel)
              ▼                                          ▼
          sequencer ─────────────────────▶ feature buffers ─▶ feature_engine ─▶ 16 (A, B) pairs
                                                                     │
                       class ◀─ linear_classifier (48 MACs, argmax) ◀─ threshold_quantizer (8-bit codes)
```

Design decisions [`RTL_REPORT.md` §4–5]:
1. **Zero-phase filtering, as in training.** The model was trained on `sosfiltfilt` output, so the
   core buffers the 3 s epoch and runs forward then reverse passes, including scipy's 27-sample
   odd padding and `zi·x0` initial states. Samples keep arriving during processing (4096-deep
   ring).
2. **Gain-balanced biquads.** scipy puts the whole gain (7.7·10⁻⁹ for delta) in the first section;
   it is redistributed so every partial cascade peaks at 1. It is the same filter, float
   difference ≤ 3·10⁻¹².
3. **Log/divide/sqrt-free quantizer.** Every feature is monotone in a ratio A/B, so `f ≥ T_k`
   becomes the exact integer test `A·2^40 ≥ C_k·B` with `C_k` in ROM; 8 steps of binary search
   give the code. One exact integer square root remains (Pearson coupling).
4. **Wide but slow arithmetic.** Up to 72×72-bit products run on shift-add multipliers. Only the
   48×36 filter multiply and the 27×27 square use DSP blocks. Throughput doesn't matter: the epoch
   lasts 2 s, processing takes 46 ms.
5. **Input resolution chosen by measurement.** At 2⁻⁶ µV, input rounding alone flipped
   gamma-power codes. At 2⁻¹⁰ µV, filter error is about 100× below one 8-bit code step.

**System integration** [`docs/board_bringup.md`; `PLAN.md` Phase 2]:
- **Route P:** Zynq PS7 (FCLK0 50 MHz) → AXI-Lite → `pain_axi` wrapper at 0x40000000 → core. A
  bare-metal PS app (`ps_app/`, no BSP, 4.6 kB of code) bridges the USB-UART to AXI. A PC
  host streams samples and reads results.
- **Route F:** a PL-only fallback demo (`RTL/pain_demo_top.v`): three committed epochs in BRAM,
  buttons and LEDs, no software.
- **Live path (built, verified on recorded data):** lab amplifier → PC (forwards raw frames only)
  → 4 Mbaud UART → **ARM preprocessing** (`ps_app/arm_chain.c`: integer average reference over
  all channels, 0.078 Hz DC removal, 50 Hz notch, conversion to 20-bit / 2⁻¹⁰ µV, ±100 µV trial
  reject) → AXI → PL. The ARM does what the product's processor would do; the PC stands in for the
  amplifier chip. A Python model of the chain (`scripts/live/arm_chain.py`) is the bit-exact
  reference for the C. A custom analog front end
  (ADS1299) is design-only future work (§10), because recording a human with a custom front end
  needs galvanic isolation and a safety case.

## 6. Verification chain

| Level | Check | Scope | Result | Source |
|---|---|---|---|---|
| Float reference vs training archive | identical features | 2 subjects | identical | `RTL_REPORT.md` §7 |
| Integer golden vs float software | class, codes, accuracy | **all 5,722 validation trials, 136 subjects** | class agreement **100%**; dataset-macro 0.4384 both; 99.80% of codes identical, rest off by 1 | `rtl_golden_validation.json` |
| Same, re-run on Ubuntu with a reconstructed split | as above | as above | **identical in every field** (trials, subjects, both accuracies, code fractions, per-feature mismatch) | `rtl_golden_validation_ubuntu.json` |
| `filtfilt_engine` RTL vs golden | filter outputs | 6 bands, 1,500 samples each | bit-exact | `RTL_REPORT.md` §7 |
| `pain_classifier_top` RTL vs golden (Icarus) | 32 A/B, 16 codes, 3 logits, class, stray-trigger drop | 10 epochs: 8 real (4 datasets, all 3 classes), 1 saturation stress, 1 all-zero | **10/10 bit-exact** | `RTL_REPORT.md` §7 |
| `pain_axi` (AXI-Lite) vs golden (Icarus) | same, driven only through AXI writes | 10 epochs + back-to-back | 10/10 bit-exact; on-chip latency counter 2,305,017–2,305,544 cycles | `PLAN.md` log 2026-11-17 |
| Post-implementation netlist (xsim) | class, logits, codes, trigger drop | 10 epochs | **10/10 exact** (internal B probe bit-inverted by the optimizer; explained, primary outputs exact) | `reports/POST_SYNTH_SIM.md` |
| Post-synthesis netlist (xsim) | 16 A, 16 B, codes, logits, class, trigger drop | 10 epochs | **10/10 exact, A and B included**; latency 2,305,032–2,305,544 cycles, equal to post-implementation epoch for epoch | `reports/POST_SYNTH_SIM.md` |
| Full-set HIL host, fake board | class, logits, codes per trial; accuracy | 5,722 trials | 5,722/5,722 (host logic only); board-window macro 0.4395, native 0.4384 | `outputs/hil_fullset/hil_fullset_selftest.json` |
| Route F demo (Icarus) | class LEDs, match LED, negative test | 3 epochs + paced mode | pass; corrupted expectation leaves match LED dark | `docs/board_bringup.md` |
| **Silicon (HIL), 10 committed epochs** | class, logits, codes, sample count | 10 epochs | **10/10 bit-exact**; on-chip latency equal to simulation epoch for epoch | `reports/board/hil_host_10epochs.log` |
| **Silicon (HIL), full validation set** | class, 3 logits, 16 codes per trial; accuracy | **5,722 trials, 136 subjects** | **5,722/5,722 bit-exact**, 0 mismatches (two complete runs) | `outputs/hil_fullset/hil_fullset_board.json` |
| **Silicon, live-paced 1 kHz replay** | same, at real-time pacing | 10 random trials | 10/10 bit-exact, 999.9 samples/s | `reports/board/hil_live_10trials.log` |

The golden model is the contract: the RTL has to match it bit for bit, and the golden model is
validated separately against float software.

*Reproducibility.* The validation set was rebuilt on a second machine from the committed subject
list and split seed (`scripts/hardware/val_split.py`). It reproduces 5,722 trials and
0.4384028364271686 exactly, and every field of the summary matches the committed file.

## 7. Implementation results

Out-of-context core, Vivado 2024.2, `xc7z010clg400-1`, 50 MHz constraint [`reports/SUMMARY.md`]:

| Metric | Core (OOC) | Full system: PS7 + AXI + core | Route F demo (PL only) |
|---|---|---|---|
| Slice LUT (of 17,600) | 5,323 (30.2%) | 5,958 (33.9%) | 5,532 (31.4%) |
| Slice FF (of 35,200) | 5,031 (14.3%) | 5,722 (16.3%) | 5,137 (14.6%) |
| BRAM36 tiles (of 60) | 22.5 | 22.5 | 46.5 (sample ROM about 24) |
| DSP48 (of 80) | 10 | 10 | 10 |
| Timing at 50 MHz | met, WNS +7.279 ns, WHS +0.070 ns | met, WNS +7.024 ns, WHS +0.037 ns | met, WNS +7.007 ns |
| Estimated Fmax | about 78 MHz (OOC) | — | — |
| Power (vectorless) | 0.148 W (0.057 dynamic + 0.091 static) | 1.576 W (PS dominates) | 0.232 W |
| Latches / DRC | 0 latches | DRC clean | DRC clean |
| Source | `reports/SUMMARY.md` | `reports/bd/` | `reports/demo/` |

**Latency.** 2 s of post-stimulus data, then 2.31 M cycles of processing, about 46 ms at 50 MHz
[`RTL_REPORT.md` §6]. Only about 5 MHz is needed for real time.

**Energy per decision (derived).** 0.148 W × 46 ms ≈ 6.8 mJ for the core, from vectorless
estimates that include static power. Power has not yet been measured on the board.

## 8. On-board results

Setup: Digilent Zybo Z7-10 (replacement board; the first did not enumerate on USB), programmed over
JTAG with `scripts/hardware/load_board.sh` (`release/pain_z7.bit`, `ps7_init.tcl`,
`release/pain_ps.elf`). The PC talks to the bare-metal PS app over the on-board USB-UART at 921600
baud; the PS writes samples into `pain_axi` over AXI-Lite. Route P worked first time, so the Route F
fallback was not needed [`docs/board_bringup.md`].

| Measurement | Result | Source |
|---|---|---|
| 10 committed test epochs (8 real, stress, all-zero) | **10/10 bit-exact** (class, 3 logits, 16 codes, 3,000 samples counted) | `reports/board/hil_host_10epochs.log` |
| On-silicon processing latency (cycle counter) | 2,305,032–2,305,544 cycles on the 10 epochs, **identical to simulation epoch for epoch**; 2,304,948–2,305,544 cycles over the full set; **46.1 ms** at 50 MHz | same; `hil_fullset_board.json` |
| **Full validation set on silicon** | **5,722/5,722 trials bit-exact**, 136 unseen subjects, 0 mismatches; repeated in a second complete run, also 0 mismatches | `outputs/hil_fullset/hil_fullset_board.json`; `reports/board/hil_fullset_run*.log` |
| Dataset-macro balanced accuracy, measured on the board | **0.4395** (the board window), equal to its golden expectation 0.4395206820791302 | `hil_fullset_board.json` |
| Same model on native epochs (golden = float class) | 0.4384 | `hil_fullset_board.json`, `rtl_golden_validation.json` |
| Live-paced replay at 1 kHz | 10 random held-out trials, 10/10 bit-exact, pacing 999.9 samples/s | `reports/board/hil_live_10trials.log` |
| **ILA capture on the chip** (original Zybo, same xc7z010; ILA added to the netlist, RTL unchanged, 50 MHz met, WNS +6.911 ns) | the logits and class recorded inside the FPGA equal the golden model for test epoch 0; one epoch measured stage by stage: 9 filter + scan runs of about 5.1 ms, quantizer 0.20 ms, classifier about 3 µs, result at 46.111 ms (= the latency register); 3/3 test epochs bit-exact on this board | `outputs/ila/`, `vivado/build_ila.tcl` |
| **ARM preprocessing on raw recordings**, link speed | ds005284/sub-015 (64 ch, 210 s): 16/16 results bit-exact; ds005473/sub-011 (63 ch, 1,777 s): 129/129 bit-exact, both reject flags matched. ARM sample hash = Python on every frame (1.99 M frames); 0 UART overruns; 2,012–2,078 frames/s sustained (2× real time; the 4 Mbaud link is the limit) | `reports/board/arm_stream_*.json`, `.log` |
| **ARM preprocessing, real time** (1 kHz) | ds005284/sub-015, 210 s: 16/16 bit-exact, hash match, 0 overruns, 1,000.0 frames/s; each result seen ≤ 47–74 ms after the epoch's last sample (46 ms PL + ≤ 20 ms host polling) | `reports/board/arm_stream_ds005284_sub-015_paced.json` |

**Why the board reports 0.4395 rather than 0.4384.** The bitstream keeps 1,000 samples before the
trigger. ds005286 and ds005291 put the stimulus 1.1 s into a 3.0 s epoch, so for their 543
validation trials the last 100 samples of the board's window are padded (last sample held). 6 of
those trials change class against the native epoch. The board matched its golden expectation on
every one of the 5,722 trials, so the difference is entirely in the input window, not the hardware.
0.4384 stays the model's headline accuracy; 0.4395 is what this board measured on this replay.

**ARM preprocessing on silicon.** The PC sends every raw channel of the public continuous
recordings (`session_merged_data`, int24, 191–194 bytes per frame) and nothing else; the ARM
computes the average reference, filters, writes Cz/C3/C4 to the PL each millisecond and queues
results. "Bit-exact" here means the board's class, logits and 16 codes equal the golden model run
on the Python chain's output, and the ARM's hash over all its output samples equals Python's, so
every preprocessed sample was checked, not only the results. Accuracy of this chain against the
lab-processed epochs was measured offline (§10.3): roughly on par. Rated trials were located in the
continuous files from the data itself, because the lab's stored event times drift from those files
[`RESULTS.md`, "Live preprocessing on the ARM"].

**Host-side timing.** Two host paths were measured. *Epoch replay* (921,600 baud, the PC reads
registers): one trial takes about 0.64 s end to end, so the full set takes 61 min (0.36 s to push
33 kB over the UART plus USB round-trips for about 16 register reads); in the paced replay demo the
result appears about 277 ms after the last sample. *ARM live chain* (4 Mbaud, the ARM queues
results): each result is seen 47–74 ms after the epoch's last sample, of which 46 ms is the PL core
and the rest host polling. The live chain is the product path; the 277 ms figure belongs to the
replay demo only.

Not yet done on the board: a power measurement (needs a USB power meter or a shunt; the vectorless
estimates in §7 stand until then).

## 9. Comparison

### 9.1 Pain decoding (software)

| Study | Stimulus | N | Classes | Protocol | Result | Source |
|---|---|---|---|---|---|---|
| **This work** | Laser | **678 (136 unseen in validation)** | **3** | **Cross-subject, held-out subjects, balanced, dataset-macro** | **0.4384 balanced** (chance 0.3333) | `rtl_golden_validation.json` |
| This work, severe vs not (linear head, not built) | Laser | same | 2 | same | 0.6175 dataset-macro | `multi_event.json` |
| Huang et al. 2013 | Laser | n/r | 2 | within / cross-individual | 86.3% / 80.3% | review §3a (AB) |
| Schulz et al. 2012 | Laser | 23 (SEC) | 2 | cross | 83% | review §3a (AB) |
| Vijayakumar et al. 2017 | Tonic thermal | 25 | 10 / 2 | leave-one-subject-out, balanced | 89.45% / 95.33% | review §3a (FT) |
| Misra et al. 2017 | Thermal | 48 data points | 2 | LOO not subject-disjoint; best-of-grid | 89.58% | review §3a (FT) |
| Mari et al. 2023 | Pressure | 25 + 15 | 2 | CV → external | 73.18% → 68.32% / 60.42% | review §3a (FT) |
| Mari et al. 2026 | Pressure | 40 + 51 + 25 | 2 | internal → external | 64% → 58% | review §3a (AB) |
| Kong et al. 2025 (qNOX) | Clinical noxious | 83 | 2 | independent validation | AUC 0.52–0.67 | review §3c (AB) |

Reading this table: the 80–95% rows are binary or multi-level on 23–48 subjects, mostly without
held-out subjects. When the same kind of study is tested on new people (Mari 2023, Mari 2026,
qNOX), it falls to 58–68% binary. Our protocol is the external-validation kind, with three
classes, which is why the number is lower and why it's the honest one [review §3d].

### 9.2 EEG/biosignal classifiers in hardware

| Work | Task | Platform | Resources / power / latency | Accuracy (protocol) | Source |
|---|---|---|---|---|---|
| **This work** | Pain, 3 classes, cross-subject | **Zynq XC7Z010** | 5,323 LUT / 5,031 FF / 22.5 BRAM36 / 10 DSP; 50 MHz; 0.148 W (vectorless); 46 ms after 2 s data | **0.4384** balanced, 136 unseen subjects, RTL = golden bit-exact | `reports/SUMMARY.md` |
| Rizal et al. 2022 | Epilepsy, 3 classes | Zynq XC7Z030, 100 MHz | LUT < 10%; 0.015 s | 90.74%, Bonn | review §4 (FT) |
| Wang, Shi, Choy 2018 | Seizure, patient-specific | Zynq XC7Z020, 100 MHz | 380 mW PL; 313 µs | sensitivity 98.4% | review §4 (AB) |
| Cao et al. (venue unconfirmed) | ECG, 5 classes | Artix-7 XC7A35T | 11,364 LUT / 21,118 FF / 28 BRAM / 0 DSP; 0.350 ms; 0.0767 mJ/inference | 99.5% MIT-BIH | review §4 (FT) |
| Gonzalez et al. 2020 (BioCNN) | Emotion | Spartan-6 | 11 GOps/W, < 1 ms | subject-specific | review §4 (AB) |
| Chen et al. 2018 (CLINK) | Neurofeedback filtering | Zynq-7030 | 0.8 W | n/a | review §4 (FT) |
| Verma et al. 2010 | Seizure features (SoC) | 1 V SoC | 9 µJ per feature vector | classifier off-chip | review §4 (AB) |

**Pain-specific hardware:** none found [review §1]. That empty row is the gap.

## 10. Limitations

1. **Accuracy ceiling.** 0.4384 is +10.5 points above chance. That's meaningful for an unseen
   person on a three-grade question, but it isn't a clinical-grade readout. The model follows
   trial-to-trial changes within a person (r = 0.45 between centred prediction and centred rating)
   but knows almost nothing about a person's overall level (a level-only predictor scores 0.36). That
   is why per-user calibration helps and averaging over stimuli does not (§11.1)
   [`RESULTS.md`, "Where accuracy can come from"].
2. **Stimulus-locked.** N2/P2 features need a known stimulus onset; the product goal is continuous
   monitoring with no trigger [`RTL_REPORT.md` §9.1]. **Measured (four gates):**
   - *Causal filters* (needed to process sample by sample) cost nothing measurable once the
     windows allow for the filter delay: 0.4344 with all windows 120 ms later (picked on training
     subjects) and 0.4368 with per-band offsets, vs 0.4384. The shipped weights alone drop to 0.3967.
   - *Trigger precision:* an onset error from about −50 to +100 ms costs under 1 point; −100 ms
     costs ~2 and −200 ms ~6.
   - *Self-triggering from the EEG:* a generic Cz matched filter on the ARM-chain output of 24 raw
     recordings (thresholds leave-one-subject-out) finds only 12% of trials within ±50 ms at 1 false
     alarm per minute (20% at 5/min); its best detection near each stimulus is on time for only 27%.
     Three-channel and per-user templates do worse. A **learned detector** (the 16 device features every
     50 ms on sliding windows, trained to tell "stimulus at this onset mark" from "no stimulus",
     leave-one-subject-out) does better, but most stimuli are still missed: 18.4% within ±50 ms at 1
     false alarm per minute. It separates windows near a stimulus from quiet EEG (AUC 0.81) far better
     than it can time them (AUC 0.69 against misaligned windows). At 1 false alarm per minute, 9.3%
     of stimuli are detected with the right grade [`outputs/learned_trigger/learned_trigger.json`].
     Full-cap spatial filters were not tried.
   - Detected trials keep their true-onset class 97–98%, and the continuous causal stream on raw
     data shows no loss at the true onset.

   So a continuous device is feasible **with an external stimulus marker**; finding the stimulus
   from the EEG alone failed with the detectors tried. A tonic-pain index cannot be tested on these
   laser datasets; it was tested on a separate dataset instead (§11.2)
   [`RESULTS.md`, "Toward a continuous device"; `outputs/causal_filter/`, `outputs/self_trigger/`].

   ![Causal filters: accuracy by variant](figures/causal_filters.png)

   ![Trigger-error tolerance of the shipped model](figures/trigger_tolerance.png)
3. **Reference and ICA preprocessing.** Training data were average-re-referenced over 32–64
   channels and ICA-cleaned before Cz/C3/C4 were picked; the three electrodes are the output of
   feature selection (12 of the 16 features use Cz alone), not a limit on what is recorded. **With a
   full-cap lab amplifier (the live path, §5) the ARM computes the same average reference before
   picking the three channels, so the reference matches training.** On the lab's raw recordings
   (no filtering, no cleaning) the ARM chain scores within −2.8 to +1.7 points of the
   lab-processed epochs on the same trials (0.4545 vs 0.4373 on 840 trials; 0.4459 vs 0.4737 on
   958; 85–87% same class); the subsets are about 1/6 of the validation set, so read this as "no
   large loss" [`outputs/arm_chain/arm_chain_eval*.json`]. ICA on the ARM is not built. The reference matters
   only for a future device that physically has three electrodes plus a reference (e.g. the
   ADS1299 front end). For that case, **measured:** the shipped model fed linked-mastoid-referenced input drops from 0.4384
   to 0.4051 (−3.3 points; −4.1 on the six datasets with true mastoid channels). Refitting the head
   and 8-bit bounds on mastoid-referenced training data recovers it (0.4438, inside noise). That
   refit changes only the ROM contents; it is verified bit-exact at golden level (100% class
   agreement, 5,722 trials) and fits the RTL widths
   [`outputs/reference_mismatch/reference_mismatch.json`, `reference_mismatch_golden.json`;
   `RESULTS.md`]. **ICA cleaning, measured:** with the lab's filters and average reference but
   no ICA, accuracy is 0.4280 (−1.0, inside noise); dropping the 30 Hz low-pass too gives 0.4460
   (no measurable effect). Automatic ICA with the standard ICLabel classifier is also inside noise:
   0.4427–0.4460 when fitted live-style (cross-fitted, so no trial cleans itself). A component marker
   we trained on the lab's own marks was clearly *worse* (0.3828–0.3930), because its wrong
   removals cut the evoked potential the features rely on. So the live chain is: 1–100 Hz band-pass
   + notch → average reference → Cz/C3/C4, with a ±100 µV trial reject; ICA is optional and, if
   used, marked by ICLabel's conservative eye-blink rule [`outputs/ica_cleaning/ica_cleaning.json`;
   `RESULTS.md`]. The lab's manual trial deletion before ICA remains unmeasured.
4. **Laser-power confound.** Stimulus intensity alone predicts nearly as well as EEG; EEG adds
   +1.88 points on top of it [`RESULTS.md`].
5. **Epoch window vs bitstream.** The core is built with 1 s pre-trigger. Two of nine datasets have
   a 1.1 s pre-stimulus epoch, so board replay of those 543 trials pads 100 samples, and 6 of them
   change class (board-window 0.4395 vs 0.4384) [`outputs/hil_fullset/hil_fullset_selftest.json`].
   0.4384 stays the headline: it is the model's accuracy on the native epochs.
6. **Netlist timing simulation.** The netlist simulations are functional; `post_impl.sdf` is
   generated but not simulated [`reports/POST_SYNTH_SIM.md`].
7. **Silicon power not measured.** Power figures are Vivado vectorless estimates; on-board
   measurement needs a USB power meter or a shunt and has not been done. Live EEG from a person through the board is not yet done; all
   silicon results so far replay public recordings (raw continuous recordings for the ARM chain).
   The LSL bridge for the lab amplifier is verified against a simulated amplifier only (§11.4).
8. **Subject-sampling uncertainty.** The ±0.7-point noise floor applies to paired comparisons on the
   full validation set. Absolute numbers on subject subsets (calibration: 111 subjects; ds008349: 31
   held-out people) carry ±3 to ±6 points; their confidence intervals are given where quoted.

## 11. Toward a real-time pain device: what was measured beyond the core

The core answers "how hard did this stimulus hurt?" for a stranger. A device for real use raises four
more questions. Each was measured with the locked split (validation only, test never scored) or, for
ongoing pain, a new dataset with its own split fixed before any result. Nothing shipped changed.

### 11.1 Where can accuracy come from?

**More data of the same kind.** Training subjects were subsampled as whole people (6 seeds). The
device's linear head gains +0.2 points per doubling (±0.3): it is saturated. Gradient boosting gains
about 1.3–1.4 points per doubling, so a bigger model with more data might add 1–2 points, not a jump
[`outputs/learning_curve/learning_curve.json`].

![Learning curve](figures/learning_curve.png)

**Averaging over the last N stimuli makes it worse** (0.4384 → 0.3489 at N = 10). The model tracks
within-person changes (r = 0.45) but not a person's level, and laser intensity varies from trial to
trial, so averaging blurs exactly what the model sees [`outputs/multi_event/multi_event.json`].

**Per-user bias calibration** (3 numbers from the first 20 stimuli, about 4–18 min of rated
stimuli) is the largest lever. On 111 validation subjects, same trials for every arm, paired subject
bootstrap within dataset:

| arm | three-class uncal. → calibrated | severe uncal. → calibrated |
|---|---|---|
| rating prior only (no EEG) | 0.3333 → 0.3180 | 0.5000 → 0.5404 |
| laser setting only | 0.4223 → 0.4788 | 0.5725 → 0.6550 |
| **EEG (device head)** | 0.4589 → **0.5256** | 0.6457 → **0.6926** |
| **EEG + laser setting** | 0.4849 → **0.5485** | 0.6326 → **0.7012** |

Calibration gain for the EEG head: +7.2 points three-class [95% CI +2.3, +13.5]. Calibration does
not work through the rating prior alone (0.318). The best measured device configuration is EEG +
stimulator setting + calibration: 0.5485 three-class, 0.7012 severe-or-not
[`multi_event.json`, `calibration_controls_*`].

![Calibration](figures/calibration.png)

### 11.2 Can EEG follow ongoing pain continuously?

The laser datasets contain only brief stimuli. A data survey of public pain EEG
[`docs/data_survey.md`; facts read from the sources] found one dataset with a continuous rating:
**OpenNeuro ds008349** (CC0, Université Laval). It has 124 adults; the thermode holds three
per-person heat levels for 500 s in 9 blocks while the person rates pain continuously, and there is
63-channel EEG at 1 kHz. Design fixed before results: 92 development / 31 held-out people, 1
excluded. The pipeline is fully causal, as a device would run it: log band power in 2 s windows
every 1 s, then ridge regression to the rating. The block order is the same for every person, so a
clock predicts the level; every test is therefore compared with a time-only model
[`scripts/continuous/`, `outputs/continuous_pain/`].

| held-out, 31 new people, medians | r over time | beyond circular null | right direction at level changes | between-person r |
|---|---|---|---|---|
| EEG, full cap | 0.21 | **61%** | **0.71** | −0.07 |
| EEG, Cz/C3/C4 | 0.16 | 52% | 0.69 | −0.26 |
| clock (time in run) | 0.28 | 29% | 0.62 | – |
| thermode temperature | 0.72 | 100% | 0.90 | −0.30 |

![Continuous pain tracking](figures/continuous_pain.png)

Controls [`outputs/continuous_pain/controls.json`]:
- EEG beats the clock in paired tests (null pass 64% vs 26%, Wilcoxon p = 0.003; the controls
  re-score the held-out people with their own null draws, hence 64% here vs 61% in the table).
- The tracking survives removing a per-subject time trend (r 0.18).
- EEG predicts what the temperature model misses (residual r 0.20).
- In passive runs, with the same heat and no rating task, it still follows the heat better than a
  clock, but the full-cap signal weakens.

**Reading:** EEG follows ongoing pain within a person in new people, causally, detectably but
weakly. Like the laser data, it does not tell who is in more pain, so an absolute level needs
calibration.

**Fake triggers do not substitute.** Feeding the shipped stimulus-locked core a fake trigger every
1,500 samples on these recordings (35,178 windows, 123 people) gives outputs unrelated to pain:
median Spearman r 0.017 with the rating, 0.339 balanced vs the heat level (chance 0.333), 82%
"Low" [`outputs/continuous_pain/fake_trigger_test.json`]. A continuous output needs a continuous
model.

### 11.3 Summary of the device gates

| question | answer | evidence |
|---|---|---|
| Streaming (causal) filters instead of zero-phase? | yes, no measurable cost with delay-compensated windows | §10.2 |
| How precise must the stimulus marker be? | about −50 to +100 ms | §10.2 |
| Can the device find the stimulus from EEG alone? | not yet: template 12%, learned sliding-window detector 18% of stimuli at 1 false alarm/min | §10.2 |
| More data of the same kind? | no gain for the device head | §11.1 |
| Per-user calibration? | yes, the largest lever (+7.2) | §11.1 |
| Continuous index of ongoing pain? | within a person, weak (r ≈ 0.2); not between people | §11.2 |

### 11.4 Live path to the lab amplifier

The lab's amplifier is an **ANT Neuro eego (EE-225, eego mylab)**. Per ANT's product page it offers
up to 16,384 Hz, 24 bit, an electrically separated USB-C port, an 8-bit TTL trigger input and Lab
Streaming Layer (LSL) support. The lab drives it with OpenViBE, which has an EEGO acquisition driver
and an LSL output [`docs/live_demo.md`, sources listed there].

`scripts/live/lsl_bridge.py` takes any LSL EEG stream (resampled to 1 kHz if needed) plus trigger
markers or a key press, forwards raw frames at 4 Mbaud to the Zybo's ARM chain, and verifies the run
at the end: ARM hash equals Python, and every result equals the golden model. Against a simulated
amplifier (64 channels, 1,024 Hz, LSL with markers) it passed: 3/3 results bit-exact and markers
placed within −4 to +2 ms. The run with the real board and the real amplifier is still to do.

Placement options were compared: laptop, Jetson Orin Nano, microcontroller, Zynq running Linux, or
amplifier straight into the FPGA. The laptop bridge is used for the demo. A microcontroller cannot
host LSL. A direct amplifier-to-FPGA link would need isolation and safety work. There is no
electrical path from the board to the participant; the amplifier is a certified medical device.

## 12. Future work

Each branch below starts from a measured result in this report.

- **On-device per-user calibration:** make the 3 bias registers writable and add a 20-stimulus
  calibration routine on the ARM. It is the largest measured lever (§11.1); the RTL change is small.
- **Ship the mastoid-referenced ROMs** for a real 3-electrode device. The cost is measured and
  recoverable (§10.3); it needs only `hw_golden.py --write-mem` from a mastoid-refit export and a
  rebuilt bitstream. The ICA half is already measured (inside noise, §10.3).
- **Causal (streaming) core:** measured free of accuracy cost with delay-compensated windows
  (§10.2). Building it means a forward-only `filtfilt_engine`, new window constants and refit
  ROMs; it removes the epoch buffer and the reverse pass, and the result is ready 1.12 s after
  the stimulus (120 ms shift variant).
- **Path C, a continuous per-user neurofeedback index:** causal filters, band power in sliding 2 s
  windows, no ERP features, writable per-user bias registers, artifact gate, feedback output. Its
  first measurement exists (§11.2: within-person r ≈ 0.2 on ds008349). The open problems are a
  stronger signal (full-cap spatial filters, learned features) and separating pain from task
  effects. The filter engine, feature engine, quantizer and linear classifier carry over
  [`PLAN.md` §5].
- **Self-triggering:** full-cap spatial filters to find the stimulus without a marker. A
  three-channel matched filter and a learned sliding-window detector both miss most stimuli (§10.2);
  the ARM already receives all channels on the live path.
- **More diverse data:** contact heat (OpenNeuro ds006374) to test transfer across stimulus types,
  and chronic-pain resting EEG (ds006921) for person-level screening [`docs/data_survey.md`].
- **ADS1299 analog front end** (design and simulation only): PL SPI master, DRDY-driven 24-bit
  frame reads, conversion to the core's 20-bit / 2⁻¹⁰ µV format, a 50 Hz notch. A human recording
  needs battery power, galvanic isolation and its own safety case [`PLAN.md` §4].
- **Artifact rejection in hardware:** a ±100 µV per-channel comparator that turns a blink into
  "no decision" [`RTL_REPORT.md` §9.2].

## 13. Conclusion

The project delivers what it set out to prove: a pain-intensity classifier for unseen people that
runs on a small FPGA with bit-exact equivalence to its software, verified on all 5,722 validation
trials on silicon, with a real-time live path through the ARM. It also measures where the real
limits of an EEG pain device lie. A stranger's pain grade from three electrodes is +10.5 points
above chance. Twenty calibration stimuli add about 7 more. Streaming hardware costs nothing. Ongoing
pain is trackable within a person, but weakly. The gap between this and a clinical device is a
research problem (a person's pain level, trigger-free operation, a stronger continuous signal), not
an engineering one: the hardware is ready for whichever model answers it.

## References

BibTeX for all entries: `docs/references.bib`. Verification level of each paper (full text or abstract only): `docs/literature_review.md`.

1. X. Zhao et al., “A comprehensive EEG dataset of laser-evoked potentials for pain research,” *Sci. Data*, vol. 12, p. 1536, 2025.
2. G. Huang et al., “A novel approach to predict subjective pain perception from single-trial laser-evoked potentials,” *NeuroImage*, vol. 81, pp. 283–293, 2013.
3. E. Schulz et al., “Decoding an individual’s sensitivity to pain from the multivariate analysis of EEG data,” *Cereb. Cortex*, vol. 22, pp. 1118–1123, 2012.
4. V. Vijayakumar et al., “Quantifying and characterizing tonic thermal pain across subjects from EEG data using random forest models,” *IEEE Trans. Biomed. Eng.*, vol. 64, pp. 2988–2996, 2017.
5. G. Misra et al., “Automated classification of pain perception using high-density electroencephalography data,” *J. Neurophysiol.*, vol. 117, pp. 786–795, 2017.
6. T. Mari et al., “Systematic review of the effectiveness of machine learning algorithms for classifying pain intensity, phenotype or treatment outcomes using EEG data,” *J. Pain*, vol. 23, pp. 349–369, 2022.
7. T. Mari et al., “External validation of binary machine learning models for pain intensity perception classification from EEG in healthy individuals,” *Sci. Rep.*, vol. 13, p. 242, 2023.
8. T. Mari et al., “External validation of EEG-based machine learning models for continuous pain prediction,” *J. Pain*, art. 106416, 2026.
9. Q. Han et al., “The prediction of acute postoperative pain based on neural oscillations measured before the surgery,” *Neural Plast.*, art. 5543974, 2021.
10. H. Alshehri et al., “Decoding pain: a comprehensive review of computational intelligence methods in EEG-based brain–computer interfaces,” *Diagnostics*, vol. 15, p. 300, 2025.
11. M. M. van der Miesen et al., “Neuroimaging-based biomarkers for pain: state of the field and current directions,” *Pain Rep.*, vol. 4, e751, 2019.
12. E. S. d. S. Pinheiro et al., “Electroencephalographic patterns in chronic pain: a systematic review of the literature,” *PLoS ONE*, vol. 11, e0149085, 2016.
13. H. Kong et al., “QNOX index for quantification of intraoperative nociception and analgesia: a prospective single-centre validation study,” *Br. J. Anaesth.*, 2025.
14. Y. Zhuang et al., “From normative values to pain assessment models: a large-scale study of laser-evoked brain responses,” *NeuroImage*, vol. 341, art. 122251, 2026.
15. S. Afrasiabi et al., “Differentiation of pain levels by deploying various EEG synchronization features and a dynamic ensemble selection mechanism,” *Physiol. Meas.*, vol. 41, 2020.
16. F. A. Alenizi et al., “Automated pain severity detection by using adaptive band-wise GNN technique with EEG signals,” *Cogn. Neurodyn.*, vol. 20, p. 141, 2026.
17. A. Rizal et al., “FPGA-based implementation for real-time epileptic EEG classification using Hjorth descriptor and KNN,” *Electronics*, vol. 11, p. 3026, 2022.
18. Z. Chen et al., “CLINK: Compact LSTM inference kernel for energy efficient neurofeedback devices,” in *Proc. ISLPED*, 2018.
19. T. Cao et al., “FPGA-based real-time ECG classification system using quantized Inception-ResNeXt neural network and CWT approximation,” manuscript (venue to be confirmed).
20. N. Verma et al., “A micro-power EEG acquisition SoC with integrated feature extraction processor for a chronic seizure detection system,” *IEEE J. Solid-State Circuits*, vol. 45, pp. 804–816, 2010.
21. M. H. Chowdhury et al., “Machine learning based hardware architecture for DOA measurement from mice EEG,” *IEEE Trans. Biomed. Eng.*, vol. 69, pp. 314–324, 2022.
22. H. A. Gonzalez et al., “BioCNN: A hardware inference engine for EEG-based emotion detection,” *IEEE Access*, vol. 8, pp. 140896–140914, 2020.
23. L.-H. Wang et al., “A novel real-time threshold algorithm for closed-loop epilepsy detection and stimulation system,” *Sensors*, vol. 25, p. 33, 2024.
24. H. Wang et al., “Hardware design of real time epileptic seizure detection based on STFT and SVM,” *IEEE Access*, 2018.
25. H. Marzbani et al., “Neurofeedback: a comprehensive review on system design, methodology and clinical applications,” *Basic Clin. Neurosci.*, vol. 7, pp. 143–158, 2016.
26. B. Wang et al., “EEG-based closed-loop neurofeedback for attention monitoring and training in young adults,” *J. Healthc. Eng.*, art. 5535810, 2021.
