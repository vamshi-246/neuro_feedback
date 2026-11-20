# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Current phase: submission sprint (read PLAN.md first)

This is the user's major technical project + R&D, due **by 2026-12-02** (extended from 2026-11-28, told 2026-11-21; graded on demo, report and end-sem presentation), targeting a **Zybo Z7-10 (`xc7z010clg400-1`)**. **`PLAN.md` is the working plan.** Follow its phases in order, tick its checkboxes, and append to its progress log when a phase completes. Decisions already made, so don't reopen them:

- **Safe-first.** Ship Path A (the existing stimulus-locked, bit-exact classifier) on the board via hardware-in-the-loop replay before anything ambitious. Tiers T0 → T1 → T2 are gated. Dates are not fixed: finish each phase as fast as possible; feature freeze is 3 days before the deadline.
- **Path C** (continuous, per-user neurofeedback index; causal filters; no ERP features) is **future work**. Originally at most one preliminary measurement; on 2026-11-21 the user explicitly asked to explore causal filters and continuous operation, measured in `RESULTS.md` "Toward a continuous device" (causal OK with a stimulus marker; self-triggering not; tonic index untestable on these data).
- **Custom analog front end (ADS1299)** is design and simulation only. Live EEG goes lab amplifier → PC → UART → Zynq PS → AXI-Lite → PL, because a custom front end on a human needs galvanic isolation and safety work. (Ethics approval for recording with the lab equipment is already granted.)
- **Literature numbers must come from sources actually fetched and read**, with each paper's protocol stated (within- vs cross-subject, classes, split). Never from recall.
- The hardware's accuracy is **0.4384** (no-MVAR, integer golden = RTL). Don't quote 0.4459 (that's the float model with AR columns, which wasn't built).

Environment: work moved from a Windows PC to an Ubuntu clone on 2026-11-16. Check tool availability (`which vivado iverilog verilator python3`) before assuming. `data_cache/` (raw `rerefer` EEG) is gitignored and may be absent; anything calling `hw_common.load_subject` fails without it. The committed `sim/*.mem` vectors are enough for simulation and board replay.

## Project goal and status

An FPGA implementation of EEG-based pain classification (target: Zynq-7010, `xc7z010clg400-1`) for a neurofeedback device. Work has two halves that must stay in lock-step:

1. **Python research/training pipeline** (`scripts/preprocessing/`) — builds features from nine OpenNeuro laser-pain EEG datasets (678 subjects, 28,452 trials), selects 16 features, fits a linear head, exports it.
2. **Verilog RTL** (`RTL/`) — reproduces the *deployed* model (`three_class__no_mvar`) bit-exactly: Cz/C3/C4 @ 1 kHz + stimulus trigger in → class (Low <4 / Moderate 4–<7 / High ≥7) out.

The deployed model is **not recurrent**: 16 hand-defined scalar features → 8-bit quantizer → `logits = W_eff·q + b_eff` (3×16) → argmax. The LSTM docs (`LSTM_HARDWARE_REFERENCE.md`, `DS005285_LSTM_ARCHITECTURE.md`, `train_lstm.py`) describe a superseded 0.4479 baseline; `train_lstm.py` is only imported for its data loaders. Datasheet accuracy: **0.4459** three-class / **0.6201** severe (dataset-macro balanced accuracy, unseen subjects); noise floor is ≈±0.7 pts, so differences under ~1.5 pts are not real.

Read first: `RTL_REPORT.md` (RTL spec, verification, **open issues list**), `FPGA_DEPLOYMENT.md` (what ships and why), `RESULTS.md` (every experiment, including negative results kept so they are not repeated). `hardware.html` is the pipeline spec. `archive/` is dead legacy (threshold-based RTL, old instructions) — don't build on it.

Known open issues (from `RTL_REPORT.md` §9): model is stimulus-locked but product is meant to be continuous; training signal used full-montage average re-reference + ICA that a 3-electrode device cannot reproduce (accuracy loss unmeasured); Vivado synthesis/timing never run; Verilator not yet adopted.

## Commands

The repo docs write `py` (Windows launcher). Use `python3` (Ubuntu) or `python` instead. `RTL/pain_classifier.xdc` only defines a 50 MHz clock with no pins. Board pins (Zybo Z7 sysclk, LEDs, buttons) must come from Digilent's master XDC.

```bash
# Python tests (unittest-style, no data build or training needed)
python -m unittest discover tests
python -m unittest tests.test_pipeline_contract          # one file
python -m unittest tests.test_pipeline_contract.FeatureArchiveContractTests.test_valid_archive_passes_and_is_copied   # one test

# RTL simulation (Icarus, run from repo root; vectors are committed, no EEG data needed)
bash sim/run_sim.sh            # filter unit test + all 10 system epochs
bash sim/run_sim.sh unit       # filtfilt_engine only (6 bands)
bash sim/run_sim.sh top 3      # first 3 system epochs only
# Icarus does ~2.5k cycles/s: ~15–20 min per system epoch, so epochs run as parallel processes.

# Synthesis (from RTL/; override part with -tclargs <part>)
vivado -mode batch -source synth_vivado.tcl
```

Regenerating hardware artifacts after any model/feature change (RTL itself needs no edit unless the feature list changes):

```bash
python scripts/preprocessing/export_deployment.py        # refit from locked split -> outputs/deploy/deployment_model.json
python scripts/hardware/hw_golden.py --write-mem         # golden model + RTL/mem/*.mem ROMs
python scripts/hardware/gen_filter_unit.py sim           # sim/unit_*.mem
python scripts/hardware/gen_test_vectors.py --out sim    # sim/ep_raw.mem, exp_*.mem
python scripts/hardware/evaluate_golden.py               # golden vs float on all 5,722 val trials
```

Data/feature rebuild (raw recordings expected in `data_cache/`, gitignored, as are `outputs/**/*.npz|*.pt`):

```bash
python scripts/preprocessing/download_dataset.py --datasets ds005280 --all-subjects --cache-dir data_cache --workers 4
python scripts/preprocessing/build_rich_pilot.py --datasets ds005284 ds005285 ds005286 ds005289 ds005291 ds005292 ds005293 ds005280 ds005473 --out outputs/rich_full/rich_all9_features.npz   # ~6 min
python scripts/preprocessing/severe_detection.py && python scripts/preprocessing/personalized_head.py && python scripts/preprocessing/hardcoded_16.py   # pivots; defaults come from winning_config.py
```

## Architecture (the parts that span several files)

**Single source of truth chain.** `rich_feature_extraction.py` (float reference feature definitions) → `winning_config.py` (599-col pool, tuned settings, locked split, selected 16 columns) → `export_deployment.py` (folds standardization into weights: `W_eff = W/sd`, `b_eff = b − W_eff·mean`; fits 8-bit `[low, high]` bounds on training rows only; writes `outputs/deploy/deployment_model.json`) → `scripts/hardware/hw_golden.py` (bit-exact **integer** model of the RTL; also generates `RTL/mem/*.mem`) → RTL. The golden model is the contract: RTL must match it bit for bit (A/B pairs, 16 codes, 3 logits, class), and the golden model is separately validated against float software (100% class agreement on 5,722 validation trials). Change a feature → update all links in this chain.

**Locked split.** All accuracy numbers use one fixed subject split stored in `outputs/all9_full/all9_pain_lstm_final_seed20260726.pt` (a split record, not a model, despite the name). The test set is never touched. Never re-baseline against a different split; take defaults from `winning_config.py`.

**Dataset registry.** `dataset_registry.py` separates `REGISTRY` (approved for pooled training) from `DOWNLOAD_REGISTRY` (prefetch-only candidates) so downloading cannot silently admit a dataset. `pre_stim_s` differs per dataset (1.0 vs 1.1 s) — never assume it. Ratings come from the lab's `derivatives/rerefer/*.set` files read via `eeglab_io.py`.

**RTL structure** (`pain_classifier_top.v` orchestrates): raw 4096-deep ring buffer → on trigger, buffers a 3 s epoch (1 s pre / 2 s post) → `filtfilt_engine` (4 DF2T biquads, one shared multiplier, forward→reverse zero-phase to match `sosfiltfilt`, incl. scipy's 27-sample odd padding and `zi·x0` init) runs 9 times per epoch (band × channel) → `feature_engine` produces 16 (A, B) integer pairs → `threshold_quantizer` turns each into an 8-bit code via binary search on `A·2^40 ≥ C_k·B` (no log/div/sqrt in hardware except one exact integer sqrt) → `linear_classifier` (48 MACs + argmax). Throughput is irrelevant (46 ms processing per 2 s epoch at 50 MHz), so wide arithmetic uses slow shift-add (`mul_seq.v`, `isqrt_seq.v`) rather than DSPs.

**Hardware-design invariants** (violating these breaks bit-exactness with training): biquads are gain-balanced (scipy puts all gain in section 1; redistributed so each partial cascade peaks at 1); input is signed 20-bit with LSB 2⁻¹⁰ µV (2⁻⁶ measurably flipped codes); 15 of 16 features are signed so the quantizer path must be signed; rounding is round-half-up with saturation; no softmax and no standardization stage in hardware.

**ROM paths.** `rom_sync.v` loads `.mem` files via `$readmemh` using top-level parameters (`COEF_FILE`, `TH_FILE`, `W_FILE`, `B_FILE`); `sim/run_sim.sh` copies `RTL/mem/*.mem` into `sim/` (those copies are gitignored; `sim/exp_*.mem`, `unit_*.mem`, `ep_raw.mem` vectors are committed). `synth_vivado.tcl` passes absolute paths.

## Conventions worth knowing

- Report **balanced** accuracy (plain accuracy rewards always answering "Moderate": 43.7%). Prefer dataset-macro for datasheet claims; per-user/calibration numbers come from 12 favourable subjects (ds005285, ds005473) and should be quoted only as deltas.
- Per-user calibration (`personalized_head.py`) runs off-device; bias-only (3 numbers) captures most of the gain and would only make the bias register file writable.
- RTL is plain Verilog-2005 (`iverilog -g2005`): inferred RAM/ROM, synchronous reset, no latches.
- `outputs/` holds committed small JSON/CSV/PNG results; large archives are regenerated, not committed. `scripts/temp.py` is scratch.
