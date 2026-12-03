# Project plan: FPGA pain classifier, submission sprint

Written 2026-11-16. Deadline: **2026-12-02** (extended from "any day up to 2026-11-28"; user,
2026-11-21). **Dates are not fixed:** work through the phases in order as fast as possible;
the day budgets below are upper limits, not targets. Board: **Zybo Z7-10, `xc7z010clg400-1`**. Context: major technical
project + R&D. Priority is a **safe, complete, defensible prototype first**;
everything ambitious is gated behind it.

## 0. Strategy in one paragraph

Ship **Path A**: the existing stimulus-locked, bit-exact RTL classifier, synthesized,
running on the Zybo, and proven on silicon against the golden model. Do this with
hardware-in-the-loop (HIL) replay of real EEG trials streamed from a PC. Wrap it in an
honest, well-cited literature comparison. Real lab EEG streamed through the same path is
the first stretch. A custom analog front end (ADS1299) and the continuous Path C are
presented as **designed future work**, not promised results. Every tier below produces
a submittable project on its own.

| Tier | What it proves | Submittable alone? |
|---|---|---|
| **T0** | Synthesizes, meets timing, runs on the board, matches golden bit for bit | **Yes, this is the safe submission** |
| **T1** | Literature comparison table + real or live-paced EEG through the board | Yes, a strong submission |
| **T2** | One novelty measurement (reference mismatch or causal-filter cost) + AFE interface design | Good-grade extra |
| **T3** | Path C (continuous, per-user index) | Future work chapter only |

## 1. Open questions: status

| # | Question | Answer (2026-11-16) | Consequence |
|---|---|---|---|
| Q1 | Vivado available? | **Yes.** Vivado 2024.2 installed on this Ubuntu machine at `/tools/Xilinx/Vivado/2024.2` (`source settings64.sh`); Digilent board files in `~/.Xilinx/Vivado/2024.2/data/boards/board_files`; Zybo Z7 master XDC in `RTL/Zybo-Z7-Master.xdc` | Phase 1 done; Phase 2 unblocked |
| Q2 | Zybo Z7-10 in hand? | Yes (currently with a friend; collect it) | Phase 2 as planned |
| Q3 | Which CHCi amplifier; does it stream (LSL / SDK / TCP)? | **ANT Neuro eego (EE-225, eego mylab), LSL per ANT; OpenViBE in use** (2026-11-26) | Decides Phase 4 option 1 vs 2/3 |
| Q4 | Ethics approval for recording? | **Already approved** | Live recording in Phase 4 is allowed (still via the certified lab amplifier, not a custom AFE) |
| Q5 | Deadline and grading | **2026-12-02** (extended from 2026-11-28; user, 2026-11-21). Graded on **demo, report, end-sem presentation** | Demo quality matters as much as results: plan a polished live/replay demo |
| Q6 | Raw EEG (`data_cache/`) | **Downloaded 2026-11-19** (678 subjects, verified) | Unblocks full-set HIL and Phase 5 |

## 2. Schedule

Phases run in order (Phase 3 in parallel). Each step lists acceptance criteria. A step is done only when
they are met and committed.

### Phase 0: Setup (budget ≤ 1 day)
- [x] Answer Q1–Q5 (Q3, the lab amplifier, is still pending; see §1).
- [x] Vivado available (Q1). Digilent board files for Zybo Z7-10 installed.
- [x] (iverilog and verilator installed on Ubuntu) Get a fast simulator: Icarus (`iverilog`, e.g. via OSS CAD Suite for Windows) and,
      if possible, **Verilator** (≈100× faster than Icarus here).
- [x] (done 2026-11-19: all 678 subjects, 19 GB) Start downloading the validation subjects' `rerefer` derivatives into
      `data_cache/` **in the background** (`scripts/preprocessing/download_dataset.py`).
      This is not a blocker for T0. It is needed only for full-set HIL and T2.
- [x] Start the literature review in parallel (Phase 3). It is independent of the RTL.

**Accept:** `bash sim/run_sim.sh unit` passes locally; Vivado opens; download running.

### Phase 1: Synthesis and timing, the critical path (budget ≤ 2 days)
- [x] `cd RTL && vivado -mode batch -source synth_vivado.tcl`. Fix the first-run issues.
      Expected suspects:
  - `$readmemh` paths
  - BRAM inference of the 4096×60 ring and work RAM (must be BRAM, not LUTRAM or FFs)
  - inferred DSPs on the 48×36 filter multiply
  - the critical path through the 88-bit round/saturate (add one register stage in
    `filtfilt_engine.v` if needed)
- [x] If 50 MHz fails, drop to **25 MHz**. Real time only needs about 5 MHz. Don't
      spend more than half a day chasing timing.
- [x] Run `report_power` (vectorless is fine; SAIF from simulation if time allows).
- [x] Commit `reports/` with `utilization_impl.rpt`, `timing_impl.rpt`, `power.rpt`,
      and a one-table summary: LUT, FF, BRAM36, DSP48, Fmax/WNS, power, latency in
      cycles and ms.
- [x] Post-synthesis functional sim of at least 1 epoch, if time allows (post-synth and post-impl, epochs 0-9 each, 2026-11-19; see `reports/POST_SYNTH_SIM.md`).

**Accept:** routed design, WNS ≥ 0 at the chosen clock, no latches, resource table
committed.

### Phase 2: Board bring-up (budget ≤ 3 days)

Two routes, with an explicit switch-over point.

**Route P (primary): Zynq PS + AXI-Lite + PC host over UART**
```
PC (python hil_host.py) ─USB-UART─▶ PS (Vitis bare-metal) ─AXI-Lite─▶ pain_axi wrapper ─▶ pain_classifier_top (PL)
                         ◀── class, logits, 16 codes, cycle count ──┘
```
- [x] `RTL/pain_axi.v`: AXI-Lite slave around `pain_classifier_top`. Registers:
  - sample write (cz/c3/c4 + trigger bit; each write = one `s_valid`)
  - status (busy, result_valid, triggers_dropped)
  - result class, 3 logits, 16 codes
  - free-running cycle counter (to measure latency on silicon)
- [x] Block design: Zynq PS7 + `pain_axi`, PL clock from FCLK (50 or 25 MHz).
- [x] Vitis app (done as BSP-free bare-metal `ps_app/`; compiled 2026-11-19, `release/pain_ps.elf`, 1,428 B; runs on the board, 2026-11-20): receive samples from UART, write them to PL, return results.
- [x] `scripts/hardware/hil_host.py` (**10/10 bit-exact on the board, 2026-11-20**): sends `sim/ep_raw.mem` epochs, compares against
      `sim/exp_cls.mem` / `exp_logit.mem` / `exp_q.mem`, prints PASS/FAIL per epoch.
- Bandwidth check: 3 ch × 3 B × 1 kHz ≈ 9 kB/s real time. UART at 921600 baud ≈ 92 kB/s,
  so replay runs **faster than real time** (the core only counts `s_valid` pulses, not
  wall time).

**Route F (fallback, PL only, no software):**
- [x] (written and simulated, not on hardware: `RTL/pain_demo_top.v`, 3 epochs, see `docs/board_bringup.md`) Wrapper with 1–2 committed epochs in a BRAM ROM (each epoch is about 5 BRAM36;
      the core already uses about 25 of 60), button = trigger, LEDs = class plus a
      "matches golden" LED.

**Switch-over:** if Route P doesn't return a result over AXI after **1.5 days of effort**,
build Route F (about 1 day) so a working board demo exists, then continue P if time
remains.

**Verified (2026-11-17, from the installed Digilent board files):** sysclk 125 MHz; the PS UART is on MIO48 (out)/MIO49 (in), i.e. PS UART1, so Route P uses the PS.

**Verify before writing constraints (done, see above):**
- Zybo Z7 sysclk pin and frequency (believed to be 125 MHz on K17) against Digilent's
  master XDC.
- That the on-board USB-UART goes to PS MIO, not PL pins (this is why Route P uses the PS).

**Accept (P):** 10/10 committed epochs bit-exact on the board (class, logits, codes), plus
a measured on-silicon latency. **Accept (F):** 1–2 epochs correct on LEDs, plus a demo
video.

### Phase 3: Literature review and comparison (in parallel, started 2026-11-16)

Deliverable: `docs/literature_review.md` + `docs/references.bib`. **Rule: every number
must be cited from the paper itself, fetched and read. Never from memory.** Mark the
protocol on every row, because most published pain-EEG accuracies are within-subject,
binary, small-N, or use leaky splits, and look far better than an honest cross-subject
three-class number.

Three comparison tables:
1. **Software EEG pain decoding:** paper, year, stimulus (laser/heat/cold-pressor/chronic),
   N subjects, channels, classes, **within- vs cross-subject**, split method, metric
   (plain vs balanced), accuracy.
2. **EEG/biosignal classifiers on FPGA/ASIC:** task (seizure, emotion, MI, ECG…),
   device, LUT/FF/BRAM/DSP, clock, power, latency, accuracy. Normalize where possible.
3. **Pain-specific hardware / wearable pain monitors:** expected to be very sparse.
   Its sparseness is itself the gap statement.

Seed sources. All are **unverified recall**: confirm each exists and read the numbers
from the paper before using them.
- The dataset paper for ds005284–ds005473 (likely `papers/2026.02.23.707488v1.full.pdf`;
  read it first).
- Huang, Hu, Iannetti et al., NeuroImage 2013: predicting pain from single-trial
  laser-evoked potentials, within- and cross-individual.
- Schulz et al., Cerebral Cortex 2012: decoding pain sensitivity from EEG.
- Vijayakumar et al., IEEE TBME 2017: tonic thermal pain, random forests.
- Misra et al., J Neurophysiol 2017: high-density EEG pain classification.
- Systematic reviews of ML + EEG for pain (search "machine learning EEG pain
  systematic review").
- Marzbani et al. 2016, neurofeedback review (`papers/vamshi/`).
- FPGA/ASIC EEG processors (e.g. Verma et al., JSSC 2010, seizure-detection SoC) and
  the papers already in `papers/` (FPGA ECG classifier, DLMS on FPGA).

**Novelty claims to defend.** Phrase each as "to our knowledge", and only after the
review supports it:
1. A cross-subject pain-intensity classifier validated on **678 subjects / 9 public
   datasets / 5,722 held-out trials from unseen subjects**, implemented on FPGA.
2. **Bit-exact integer equivalence** chain: float software → integer golden → RTL →
   silicon.
3. A **log/divide/sqrt-free quantizer** (`A·2^40 ≥ C_k·B` threshold search, one integer
   sqrt) and **zero-phase filtfilt in hardware**, matching the training preprocessing
   exactly.
4. Honest evaluation: balanced accuracy, subject-disjoint split, and the measured
   laser-power confound (stimulus intensity alone ≈ EEG features).

**Accept:** three tables filled with cited numbers; a one-page "where our work sits"
summary; gap statement written.

### Phase 4: Real signal through the board (T1, budget ≤ 2 days)

Pick the first option that applies:
1. **Live lab EEG via PC bridge** (needs Q3 = streams and Q4 = allowed). Amplifier →
   vendor SDK / LSL → Python → resample to 1 kHz → **average re-reference on the PC if
   a full cap is worn** (this reproduces the training reference; only ICA is missing)
   → pick Cz/C3/C4 → scale to 20-bit / 2⁻¹⁰ µV → UART → board. Trigger from a lab
   stimulus marker, or a key press for the demo.
2. **Existing lab recordings** (no new human recording) replayed live-paced at 1 kHz.
3. **Public data live-paced replay** (always possible): stream held-out trials at real
   1 kHz and show live classification on screen and LEDs.

- [x] (2026-11-20: 5,722/5,722 bit-exact on silicon, board-window 0.4395; live-paced replay 10/10; demo video still to record) Optional, if `data_cache/` finished downloading: **full validation-set HIL**. Stream
all 5,722 trials. At about 0.3 s each that's about 30 min. Report on-silicon
dataset-macro balanced accuracy. It should equal the golden **0.4384**. This turns
"bit-exact on 10 epochs" into "bit-exact on the entire validation set, on silicon",
which is a strong headline.

**Accept:** a recorded demo video, and a stated hardware accuracy with its protocol.

### Phase 5: Stretch (T2, only if T0 and T1 are done; budget ≤ 2 days)

Pick **at most one** measurement. Both need `data_cache/`.
- [x] (done 2026-11-20: −3.3 points without retrain, recovered by a ROM-only refit, 0.4438; see `RESULTS.md`) **Reference-mismatch cost:** re-run features with `Cz − mastoid` (or the reference the
  lab amp uses) instead of the average reference, then rescore. This quantifies open
  issue #2 in `RTL_REPORT.md`, a real research contribution in a few hours of compute.
- [x] (done 2026-11-21 at the user's request, with trigger tolerance and self-triggering; see `RESULTS.md` "Toward a continuous device") **Causal-filter cost:** replace `sosfiltfilt` with causal `sosfilt`, then rescore.
  This is the first measured step toward Path C.

Design-only (no human subjects, no new hardware): **ADS1299 interface spec + SPI
master RTL + behavioural ADS1299 testbench model** (see §4). It shows the AFE path is
engineered, not hand-waved.

### Feature freeze: 3 days before the 2026-12-02 deadline, i.e. 2026-11-29
No new features after this. Bugs in demo-critical paths only.

### Phase 6: Write-up (last 3 days; report + slides can start as soon as Phase 1 results exist)
- [x] (final 2026-11-27: `docs/report/report.md` + `report.docx` via `scripts/report/build_docx.py`; open `TODO(board)`: power, video; title-page name/supervisor to fill) Report: intro and motivation → literature review and gap → dataset and honest
      evaluation protocol → model and feature selection (summarize `RESULTS.md`) →
      hardware architecture (`RTL_REPORT.md`, `hardware.html`) → verification chain →
      implementation results (resource/timing/power table) → on-board results →
      comparison tables → limitations (stimulus-locked, reference/ICA mismatch,
      accuracy ceiling) → future work (AFE, Path C, calibration).
- [~] (slides `docs/slides/mtp_final_presentation.pptx` via `scripts/report/build_slides.js`, 19 + 3 backup incl. a live-demo slide, speaker notes; viva `docs/viva_prep.md`, 32 Q&A; demo video still the user's) Slides + demo video + viva prep (expected questions: why 44% is meaningful vs 33%
      chance; why balanced accuracy; why the published 80–90% figures aren't
      comparable; why filtfilt; why no DSP for wide multiplies).

## 3. Numbers to use consistently in the report

| Claim | Value | Source |
|---|---|---|
| Hardware model | `three_class__no_mvar`, 16 features, Cz/C3/C4 | `outputs/deploy/deployment_model.json` |
| Hardware accuracy (golden = RTL) | **0.4384** dataset-macro balanced, 3 classes, unseen subjects | `outputs/deploy/rtl_golden_validation.json` |
| Float model, same feature list | 0.4386 | `FPGA_DEPLOYMENT.md` |
| Best float with AR columns (not built) | 0.4459 | `FPGA_DEPLOYMENT.md` |
| Chance | 0.3333 | — |
| Golden vs float class agreement | 100% of 5,722 trials | `rtl_golden_validation.json` |
| Processing latency | 2.31 M cycles ≈ 46 ms @ 50 MHz (+2 s post-stimulus data) | `RTL_REPORT.md` |

Don't quote 0.4459 as the hardware's accuracy. The built design is no-MVAR.

## 4. Analog front end: options, ranked for this project

| Option | Effort | Risk | Use it for |
|---|---|---|---|
| **PC bridge**: lab amplifier → SDK/LSL → PC → UART → PS → AXI → PL | Low | Low (lab amp is certified) | **T1 live demo** |
| Amplifier analog output → Pmod ADC → PL | Medium | Depends on whether the amp has analog outs (rare) | Only if available |
| **Own AFE: ADS1299** (TI eval kit or OpenBCI Cyton) → SPI on a Pmod → PL SPI master | High | **Human safety**: needs battery power, galvanic isolation and ethics approval | **Future work.** Design and simulate only, now |

ADS1299 interface notes for the design-only deliverable. Confirm every figure against
the datasheet.
- SPI master in PL (mode 1). `DRDY` falling edge starts a 24-bit status word + 8 × 24-bit
  channel read; `START` / `RESET` / `PWDN` on GPIO; data rate configurable to 1 kSPS.
- Format converter to the core's input: ADS1299 LSB = 2·V_REF / gain / 2²⁴. Multiply by
  a constant to reach LSB 2⁻¹⁰ µV, then saturate to signed 20-bit (±512 µV).
- Reference: use SRB/bias electrodes to match whatever reference the retrained model
  expects (ties into the Phase 5 reference-mismatch measurement).
- Mains: India is 50 Hz. The model's gamma band stops at 45 Hz, but a notch before the
  core is still wise for a real front end.

## 5. Path C (continuous, per-user neurofeedback index): future work only

What it needs: causal filters, sliding 1–2 s windows with running power, no ERP
features, writable per-user bias registers, artifact gate, feedback output (HDMI /
audio codec / LEDs), and **new training data** (tonic or spontaneous pain), which this
project can't collect in time. Present it as a designed roadmap. The Phase 5
causal-filter measurement, if done, is its first data point. The RTL blocks that carry
over are the filter engine, feature engine, quantizer and linear classifier.

## 6. Risks

| Risk | Likelihood | Mitigation |
|---|---|---|
| Vivado not available / install slow | Medium | Start install on day 1; lab machine as backup |
| Timing fails at 50 MHz | Medium | 25 MHz is fine (needs about 5 MHz); add a pipeline register in `filtfilt_engine.v` |
| BRAM over-use / bad inference | Low–Med | Check the utilization report first; 60 BRAM36 available, about 25 estimated |
| PS/AXI bring-up stalls | Medium | Switch to Route F after 1.5 days of effort |
| No board access | Low? | Post-implementation sim + reports as the demo |
| Ethics blocks live recording | High | Live demo uses public or existing data; never on the critical path |
| Literature numbers wrong | Medium | Cite only from fetched papers; mark the protocol on every row |
| Icarus too slow to iterate | High | Verilator; run single epochs; rely on unit tests |
| Data download too slow/large | Medium | Not needed for T0; only full-set HIL and T2 depend on it |

## 7. Progress log

Update this as phases complete (date, what was done, evidence/commit).

- 2026-11-16: plan written. Vivado and `data_cache/` absent on this PC.
- 2026-11-16: Q1/Q2/Q4/Q5 answered (see §1); dates relaxed to "as fast as possible"; Phase 3 started.
- 2026-11-16: Phase 3 draft 1: `docs/literature_review.md` + `docs/references.bib`. Key finding: no FPGA/ASIC pain-EEG classifier found; external-validation studies (Mari 2023/2026) and qNOX (Kong 2025) support the honest-protocol argument. Open items listed in §6 of the review.
- 2026-11-16: Phase 3 draft 2: SEC hardware rows verified (Verma, BioCNN, Wang 2018 XC7Z020); cold-pressor primaries and same-dataset work (Zhuang 2026, NeuroImage, N=936, no held-out classification) added; neurofeedback context added. Remaining full-text-only items in §7 of the review.
- 2026-11-16: Phase 1 done. Vivado 2024.2 is at `/tools/Xilinx/Vivado/2024.2` (not on PATH: `source settings64.sh`). Routed OOC at 50 MHz, WNS +7.279 ns, 5,323 LUT / 5,031 FF / 22.5 BRAM36 / 10 DSP48, 0.148 W, no latches; see `reports/SUMMARY.md`. RTL unchanged. Post-synth functional sim still open. Env: iverilog + verilator present; no Digilent board files (not needed for non-project flow; needed for Phase 2 block design); udev rules present; user not in `dialout` (needed for UART: `sudo usermod -aG dialout $USER`, then re-login); `data_cache/` absent.
- 2026-11-17: Q1 updated (Vivado available on Ubuntu). Post-synth/post-impl functional sim with xsim: routed netlist, 10/10 epochs exact on class, logits, 16 codes and trigger-drop; internal B probe is bit-inverted by the optimizer (A exact). Post-synth netlist verified on epoch 5 only (script bug found and fixed). Details: `reports/POST_SYNTH_SIM.md`.
- 2026-11-17: Phase 2, board-free part done. `RTL/pain_axi.v` (AXI-Lite, register map in the file header) passes 10/10 epochs bit-exact in Icarus driven only through AXI writes (class, logits, codes, stray-trigger drop, soft reset, on-chip latency counter 2,305,017-2,305,544 cycles); back-to-back epochs also pass. `vivado/build_bd.tcl` builds PS7 (FCLK0 50 MHz) + pain_axi at 0x40000000 to a routed bitstream in about 5 min: 5,958 LUT / 5,722 FF / 22.5 BRAM36, WNS +7.024 ns, hold +0.037 ns, DRC clean; whole-system power 1.576 W (PS dominates; PL core alone 0.148 W). Artifacts in `release/`, reports in `reports/bd/`. `ps_app/` (bare-metal UART<->AXI bridge) written, not compiled; `scripts/hardware/hil_host.py --selftest` passes. **Needs the board:** programming, UART bring-up, silicon 10/10 check, on-silicon latency, demo video. Runbook: `docs/board_bringup.md`. Route F not written.
- 2026-11-17: Route F written: `RTL/pain_demo_top.v` (3 committed epochs, one per class, in BRAM; MMCM 125->50 MHz; btn start, sw epoch/pace, LEDs class + golden-match). Icarus: all three classes correct with match LED lit, paced mode passes, corrupted-expectation negative test leaves match LED dark. `release/pain_demo.bit` built: 5,532 LUT / 46.5 BRAM36, WNS +7.007 ns, DRC clean. Not yet on hardware.
- 2026-11-19: `data_cache/` downloaded (678 subjects, 9 datasets, 19 GB, all verified by `download_dataset.py`; run with `.venv/bin/python`, a venv with scipy added because system pip is locked). The first Zybo was dead (no USB enumeration on the laptop); replacement due 2026-11-20, so nothing is tested on hardware yet.
- 2026-11-19: Phase 3 draft 3: Vijayakumar 2017 (N=25, leave-one-subject-out, BCA), Misra 2017 (48 data points, non-subject-disjoint LOO, best-of-grid) and Mari 2023 upgraded to full text; Cao ECG resource table corrected (28 BRAM, not 0). Still abstract-only (paywalled): Huang 2013, Schulz 2012, Zhuang 2026, cold-pressor protocols. Details in §7 of the review.
- 2026-11-19: user installed `gcc-arm-none-eabi` + `make`. Overnight unattended work (items 1–6, no board) handed to a new session via `docs/NEXT_SESSION.md`; Phase 5 deliberately not started (T2 gating).
- 2026-11-19 (overnight, unattended, items 1-6 of `docs/NEXT_SESSION.md`; no board):
  - Item 1, **done**. The split checkpoint and feature archives are not on this machine (they stayed on the Windows PC). `scripts/hardware/val_split.py` rebuilds the validation set from the committed `all9_qc.json` subject list and the split seed 20260725 (`evaluate_golden.py --split-from-seed`). `outputs/deploy/rtl_golden_validation_ubuntu.json` matches the committed file in **every field**: 5,722 trials, 136 subjects, class agreement 1.0, both dataset-macro 0.4384028364271686, identical code-mismatch fractions. Only `float_codes_match_archive` is null (no archive). `unittest`: 64 OK. Commit 8e3ee28.
  - Item 2, **done, with an explained deviation**. `scripts/hardware/hil_fullset.py prepare` builds `outputs/hil_fullset/hil_fullset.npz` (gitignored); `run --selftest` gives 5,722/5,722 bit-exact, 136 subjects. Deviation: the bitstream keeps 1,000 pre-trigger samples, but ds005286/ds005291 have onset 1100 in 3,000-sample epochs, so 543 trials get 100 padded samples. 6 of those change class: expected **board-window accuracy 0.4395206820791302**, native-epoch 0.4384028364271686 (= item 1). Both are reported. 0.4384 stays the headline. The board-day command is in `docs/board_bringup.md`. Commit aa775a5.
  - Item 3, **done**. `scripts/hardware/hil_live.py`: 1 kHz paced replay with STREAMING / WAITING / RESULT, true class and tally. Selftest: 3 trials, 3/3 bit-exact, pacing 999.6 samples/s mean. Commit f426604.
  - Item 4, **done**. Post-synthesis netlist, epochs 0-9: 10/10 exact on A, B, codes, logits, class and trigger-drop (174 min). B is exact here (the routed-netlist B complement comes from opt/place). `reports/POST_SYNTH_SIM.md` updated, logs in `reports/sim_logs/postsynth_top_ep*.log`. Commit 6e1e2e8.
  - Item 5, **done**. `make -C ps_app` needed `-lgcc` (`__aeabi_uidiv` for the baud divisor); `-Wall -Wextra` clean; 1,428 B text vs 192 KB OCM; ARM-to-Thumb `blx` checked. `release/pain_ps.elf` committed; `load_board.sh` falls back to it and creates `build/`. UART protocol unchanged; `hil_host.py --selftest` 10/10. Commit 4d38e06.
  - Item 6, **done (draft 1)**. `docs/report/report.md`: all sections of the Phase 6 outline, each number with its repo source, `TODO(board)` for silicon. Commit 7d24e66, updated in the log commit.
  - Nothing blocked. Still waiting for the board (replacement due 2026-11-20): programming, `hil_host.py` 10/10, on-silicon latency, `hil_fullset.py run`, `hil_live.py` demo video. Doc inconsistency noticed but not edited: `FPGA_DEPLOYMENT.md` says "132 unseen subjects"; the JSON and this run say 136.
- 2026-11-20: **board day, Route P works on silicon.** Replacement Zybo Z7-10 enumerates (FT2232H, `/dev/ttyUSB0/1`); `load_board.sh` programmed bitstream + PS init + `release/pain_ps.elf` first time. `hil_host.py`: **10/10 epochs bit-exact**, on-chip latency 2,305,032-2,305,544 cycles, identical to simulation epoch for epoch (46.1 ms @ 50 MHz). `hil_fullset.py run`: **5,722/5,722 trials bit-exact, 136 subjects, 0 mismatches**, twice (the first run's summary crashed on an import bug that only the board path hit; fixed, rerun), board dataset-macro **0.4395206820791302** = golden board-window expectation; native-epoch 0.4384 unchanged (difference = 543 padded onset-1100 trials, 6 class changes). `hil_live.py`: 10 trials at 999.9 samples/s, 10/10 bit-exact. T0 accept met (Phase 2 P: 10/10 + measured latency). Phase 4: stated hardware accuracy done; **demo video not yet recorded** (needs the user). Not measured: on-board power. Evidence: `reports/board/`, `outputs/hil_fullset/hil_fullset_board.json`.
- 2026-11-20: **Phase 5 measurement done: reference-mismatch cost** (`scripts/hardware/reference_mismatch.py`, `outputs/reference_mismatch/*.json`). Linked-mastoid re-reference (M1/M2 or TP9/TP10; TP7/TP8 proxy on ds005284/92/93), same 16 features, training subjects only. Control refit@avg reproduces the shipped model trial for trial (0.4384, 100% class agreement). Shipped model on mastoid input: **0.4051** (−3.3; −4.1 on 6 true-mastoid datasets). Head + bounds refit on mastoid data: **0.4438** (no measurable cost). That refit is ROM-only: ROM widths fit, golden agrees with float on 100% of 5,722 trials, no input clipping. Shipped model unchanged (in-memory only). ICA half still open. Causal-filter measurement **not** started (Phase 5 allows at most one).
- 2026-11-20: scope note from the user: the lab amplifier is most probably a 64-channel cap, so the live path computes the average reference on the PC (Phase 4 option 1) and the reference matches training; the 3 electrodes are a feature-selection result. The mastoid-cost measurement therefore applies only to a future 3-physical-electrode front end (ADS1299). Report, RESULTS.md and RTL_REPORT §9.2 reworded to that scope. Q3 (exact lab amplifier and channel count) still to confirm in the lab. ICA on the PC (precomputed unmixing) is not built.
- 2026-11-20: **ICA cleaning cost measured, on the user's request** (`scripts/live/ica_cleaning.py`, `outputs/ica_cleaning/*.json`). Source: OpenNeuro `derivatives/mark_ica` (post-ICA epochs with the lab's manual component marks, not yet removed) for the 136 validation subjects plus 36 training subjects, and the lab's script `code/preprocessing_*.m`. The lab chain is reproduced (0.4391, 99.7% same class; median 0.05 uV; ds005280 sub-190's published marks don't match its `rerefer`). Results: no ICA 0.4280 (−1.0, noise); no ICA and no 30 Hz low-pass 0.4460 (noise); automatic ICA with a marker learned from the lab's marks (F1 0.68) is worse: 0.3930 on the lab's decomposition, 0.3828 live-style (4-fold cross-fit). Live chain decided by evidence: 1–100 Hz + notch → average reference → Cz/C3/C4, ±100 µV reject, no automatic ICA. ICLabel not tested (venv install was blocked by the permission system). Not measured: manual trial deletion and channel interpolation.
- 2026-11-20: **ICLabel evaluated** (user allowed `mne-icalabel` 0.10.0 in `.venv`; `ica_cleaning.py iclabel`). Two rules fixed on the 36 training subjects (standard: top class not brain/other, F1 0.48 vs lab marks; conservative: eye p > 0.8, precision 0.78). Validation dataset-macro: lab decomposition 0.4379 / 0.4327; live-style cross-fitted ICA 0.4427 / 0.4460. All inside noise of 0.4384, so ICLabel-based automatic ICA is safe; the earlier harm came from the learned marker, not from automatic ICA as such. Live chain: ICA optional, conservative ICLabel rule if used. Docs corrected accordingly.
- 2026-11-20/21: **Live preprocessing moved to the ARM**, on the user's direction (product view: amplifier -> ARM -> PL; the laptop only forwards raw frames). `ps_app/arm_chain.c` + `scripts/live/arm_chain.py` (bit-exact reference), 4 Mbaud frame protocol, result queue, sample hash, `scripts/live/arm_stream.py` host. C == Python on all 24 locatable raw recordings (~46 M frames); fake-board selftest passes. Offline accuracy on raw continuous recordings (3 validation subjects/dataset): ARM chain 0.4545 vs lab epochs 0.4373 on the same 840 trials (r >= 0.6 location), 0.4459 vs 0.4737 on 958 (r >= 0.4); 85-87% same class, so roughly on par. Finding: the lab's event latencies drift from the published continuous files in most recordings, so trials are located from the data; ds005285 cannot be located at all. Board test deferred at the time (board busy).
- 2026-11-20: **ARM live chain verified on silicon.** Raw 63/64-channel frames at 4 Mbaud, preprocessing on the ARM: ds005284/sub-015 16/16 bit-exact (link speed and paced 1 kHz, results <= 47-74 ms after window end), ds005473/sub-011 129/129 bit-exact (2 rejects matched); ARM sample hash = Python on all 1.99 M frames; 0 overruns; ~2,000-2,080 frames/s at link speed (2x real time). Old epoch replay still 10/10 on the new build. Fixes needed on the board: `rst -system` before `ps7_init`; `startup.S` jumps past the vector area (hw_server's reset vector catch halted the BSS loop at 0x14/0x1C); host baud fallback and overrun/junk deltas. `release/pain_ps.elf` updated to this build. Evidence: `reports/board/arm_stream_*`, `docs/board_bringup.md`.
- 2026-11-21: deadline extended to **2026-12-02** (feature freeze 2026-11-29). The user explicitly asked to explore causal filters and whether a continuous device is possible, overriding Phase 5's "at most one measurement" and CLAUDE.md's Path-C scope. Measured in four gates (`RESULTS.md` "Toward a continuous device"): (1) causal filters cost nothing measurable with delay-compensated windows (0.4344 at D = 120 ms picked on training, 0.4368 per-band; shipped weights 0.3967); (2) trigger error tolerated from about -50 to +100 ms; (3) self-triggering from EEG fails with the detectors tried (generic Cz matched filter 12% within +-50 ms at 1 false alarm/min, 27% bound for that detector; 3-channel and per-user templates worse; full-cap spatial filter untried); padding approximation checked on raw streams (median feature r 0.985, 96.8% same class); (4) detected trials keep their true-onset class 97-98%, and the continuous causal stream on raw data shows no loss. Conclusion: continuous causal processing with an external stimulus marker is feasible; trigger-free operation failed with the detectors tried; a tonic-pain index needs other data. Nothing shipped changed.
- 2026-11-21: **Accuracy levers measured** (user asked whether the numbers mean anything and for the highest real-time accuracy; `RESULTS.md` "Where accuracy can come from"). More data: device linear head saturated (+0.2/doubling); boosting +2.0 over the last doubling after CV-chosen regularisation. Averaging recent stimuli lowers accuracy (0.4384 -> 0.3489 at N=10): the model tracks within-person changes (r 0.45) but not a person's level (level-only 0.36); ratings drift within sessions. Bias calibration on the first 20 trials, all 111 eligible validation subjects: three-class +7.2 paired [+2.3, +13.5] to 0.5256; severe to 0.6926; calibration alone 0.318; best = EEG + stimulator setting + calibration (0.5485 / 0.7012). Cloud move declined: data_cache (36 GB) is local and 30+ commits unpushed.
- 2026-11-21: **Data survey and continuous-pain test.** `docs/data_survey.md` (facts read from sources; best fit OpenNeuro ds008349). Downloaded ds008349 thermal active + passive runs (~32 GB, `data_cache/ds008349/`, not in REGISTRY). Causal EEG -> continuous VAS on 31 held-out subjects: median within-subject r 0.21, 61% beyond a circular-shift null (time-only 29%), step sign agreement 0.71; between-person r ~0; temperature alone r 0.72. Controls: EEG beats a clock in paired tests (null pass 64% vs 26%, p 0.003), survives detrending (r 0.18), predicts the temperature model's residual (r 0.20); passive runs stay above a clock, full cap weaker than active. `RESULTS.md` "Can EEG track ongoing pain continuously?".
- 2026-11-26: **Lab amplifier identified (Q3):** ANT Neuro eego, REF EE-225 (eego mylab), LSL support per ANT; lab uses OpenViBE (has an EEGO driver and LSL output). Built `scripts/live/lsl_bridge.py` (any LSL EEG stream -> raw frames -> Zybo ARM chain -> PL, triggers from LSL markers or keyboard, exact end-of-run verification); self-test with a simulated LSL amplifier PASS (3/3 bit-exact, hash match, markers within -4..+2 ms). Real-board run pending (board not connected). Options and runbook: `docs/live_demo.md`. pylsl 1.19 installed in .venv.
- 2026-11-27: **Write-up.** Report finalised: abstract, project timeline (§1.1), §11 "Toward a real-time pain device" (accuracy levers, ds008349 continuous pain, fake triggers, device-gate summary, eego/LSL live path), future work rewritten from measured results, conclusion; stale items fixed (calibration now on 111 subjects, host timing per path, §10.1 level vs change). Figures from committed JSONs (`scripts/report/make_figures.py`). Word version built with pandoc (`scripts/report/build_docx.py`). Deck: 19 slides told as the project journey (incl. a live-demo slide with a video frame) + 3 backup, native charts read from the JSONs, speaker notes with sources; the "impact" slide is a draft for the user to rewrite. Viva: 32 questions with sourced answers, incl. a map of the severe-pain numbers (headline 0.6175, 2-output linear head). Open: name/roll/supervisor placeholders, power measurement, demo video, real-board LSL run.
- 2026-11-27: **Sliding windows + learned "stimulus here?" detector** (user's idea: overlapping 3 s windows with a no-stimulus class). 16 features every 50 ms on the gate-3 continuous streams (23 recordings, 840 trials, 1.09 M windows), gradient boosting leave-one-subject-out, gate-3 thresholds and scoring: 18.4% of stimuli within +-50 ms at 1 FA/min (matched filter 12.0%); AUC 0.81 vs quiet EEG, 0.69 vs misaligned windows; 9.3% detected with the right grade end to end. Self-triggering still not viable; full-cap spatial filters untried. `scripts/live/learned_trigger.py`, `outputs/learned_trigger/`. Report §10.2/§11.3/§12, viva 20b, slides 13/16 updated.
- 2026-12-03: **Deck redesigned in the user's Blueprint Classic style** (docs/BLUEPRINT_CLASSIC.md): 23 slides + 3 backup, RTL schematic and system diagram drawn, demo-video slide removed. **ILA on the prototype:** `vivado/build_ila.tcl` adds an ILA to the synthesized netlist (RTL unchanged; 50 MHz met, WNS +6.911 ns). The connected board was an original Zybo (50 MHz PS clock): built its own PS init (`release/ps7_init_zybo.tcl`), bitstream (`release/pain_zybo_ila.bit`) and app (`release/pain_ps_zybo.elf`, `PS_CLK_HZ=50000000`; default build's code identical to `release/pain_ps.elf`). 3/3 test epochs bit-exact on it; ILA logits/class = golden epoch 0; epoch timeline 46.111 ms. `outputs/ila/`, slides 13-14.
