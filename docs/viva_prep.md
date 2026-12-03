# Viva preparation: expected questions and short answers

Each answer is meant to be said in about 30 seconds and points to the repo evidence behind it. The numbers
match the report (`docs/report/report.md`). **0.4384** is the hardware model's accuracy; never quote
0.4459, which is a float model with AR columns that was not built.

## A. Is the accuracy meaningful?

**1. 44% sounds low. Why is it meaningful?**
It is three-grade *balanced* accuracy on **136 people the model never saw**: 0.4384 against 0.3333
chance, +10.5 points. Balanced means each grade counts equally; always saying "Moderate" gets 43.7%
plain but 33.3% balanced. A two-output linear head on the same 16 features, asked "is this
severe?", scores 0.6175 dataset-macro (not built). With 20 calibration stimuli per person, the
hardware head reaches 0.5256 three-class.
[`outputs/deploy/rtl_golden_validation.json`; `RESULTS.md`; report §4, §11.1]

**2. Papers report 80–95%. Why are you so far below?**
Those figures are almost all binary, use 10–50 subjects, and are evaluated within one dataset. When
the same kind of model is tested on new people it falls: Mari 2023 drops from 73% in
cross-validation to 68% and 60% on two external sets; Mari 2026 from 64% to 58%; the commercial qNOX
index scored AUC 0.52–0.67 in independent validation. Ours is the external-validation kind, with
three classes. [`docs/literature_review.md` §3; report §9.1]

**2b. Vijayakumar 2017 got 89% leave-one-subject-out on 10 pain levels. Why can't you?**
What the review records about that study (full text read):
- tonic thermal pain;
- 25 subjects in one cohort;
- wavelet features of EEG independent components;
- balanced accuracy 89.45% for 10 levels;
- the same paper reports MCC 0.466 for the inter-subject case.

Ours is 678 people from nine datasets, brief laser stimuli and three fixed electrodes, scored
per dataset. The review does not establish why their number is so much higher. The honest answer is
that the protocols differ (cohort size, stimulus, features and number of datasets), and that a
single 25-person cohort has not been tested on an external set. [`docs/literature_review.md` §3a]

**3. Why balanced accuracy and dataset-macro averaging?**
- Balanced accuracy, because the classes are uneven (see Q1).
- Dataset-macro averages the balanced accuracy per dataset, because the nine datasets have different
  class mixes. Without it, a model can score by recognising which dataset a trial came from.
[report §3.3]

**3b. Which severe-pain number is yours?** (one number: **0.6175**)
| number | what it is |
|---|---|
| **0.6175** | two-output linear head, same 16 features, hardware path, all 136 subjects (`multi_event.json`) |
| 0.6039 | gradient boosting, 8 tuned columns (Pivot 1, `RESULTS.md`) |
| 0.6201 / 0.6171 | float linear head with / without AR columns (`FPGA_DEPLOYMENT.md`) |
| 0.6457 → 0.6926 | the 111-subject calibration subset, uncalibrated → bias-calibrated |

**4. How big is the noise in your numbers?**
- About ±0.7 points for paired comparisons on the full validation set, so differences under about
  1.5 points are not treated as real.
- Absolute numbers on subject subsets carry ±3 to ±6 points; confidence intervals are given there
  (calibration: +7.2, 95% CI +2.3 to +13.5).
[`RESULTS.md`; report §10.8]

**5. Did you ever look at the test set?**
No. One subject split was locked at the start (per dataset 60/20/20, seed 20260725), and every
choice was made on training subjects with grouped cross-validation. All numbers are validation; the
test split has never been scored, so it remains available for a final unbiased check.
[report §3.2]

**6. Isn't the model just learning the laser intensity?**
We measured this. Laser power alone (no EEG) scores 0.4758 pooled, and the EEG adds +1.88 points on
top of it. The deployed model never sees laser power. EEG also predicts the subjective rating
better than it predicts the physical stimulus, which is what a pain device needs. On ds008349 the
EEG still predicts what the heat temperature model misses (residual r 0.20).
[`RESULTS.md`, "The uncomfortable result"; report §3.4, §11.2]

## B. Model choices

**7. Why a linear model and not the LSTM or a deep network?**
- Every family landed in the same 44–49% band: LSTM, gradient boosting, linear. A memorisation test
  (99.99% training, 40.4% validation) showed that the features, not the model, limit accuracy.
- The linear head is also what hardware does best: 48 multiply-accumulates and no recurrence.
- The learning curve shows the linear head is saturated. Bigger models gain about 1.3 points per
  doubling of data, which is not a jump.
[`RESULTS.md`, "The diagnosis"; report §11.1]

**8. Why these 16 features?**
They were selected from a 599-column pool on training subjects. Evoked-potential (N2/P2), delta and
gamma features beat the alpha/beta/theta bands the early hardware had used (32 evoked columns alone
beat all 36 band columns). 12 of the 16 use Cz alone. [`RTL_REPORT.md` §2; report §4]

**9. Why only three electrodes?**
Feature selection chose Cz, C3 and C4; they are not a recording limit. The training data were
average-referenced over the full cap, and on the live path the ARM computes the same full-cap
average reference before picking the three channels. A future device with only three physical
electrodes would cost −3.3 points from the reference change, which a refit of the ROM contents alone
recovers (0.4438). [report §10.3]

**10. Why did you drop the MVAR/AR features?**
With them the float model scores 0.4459; without them 0.4386. The 0.73-point difference is inside
the noise threshold, and dropping them removes a per-trial least-squares solver from the hardware.
[`FPGA_DEPLOYMENT.md`; report §4]

## C. Hardware

**11. Why an FPGA when about 5 MHz of processing is enough?**
The claim is not throughput. It is a fixed, deterministic latency; bit-exact equivalence with the
trained model; low power next to the amplifier (0.148 W core, estimated); and room for a streaming
core later. A microcontroller could compute this model too. The FPGA lets us prove the chip gives
the software's answer on every trial, and it scales to the streaming and full-cap versions.
[report §7]

**12. Why filtfilt (zero-phase) in hardware?**
The model was trained on scipy `sosfiltfilt` output, and the features depend on the evoked-response
timing that zero-phase filtering preserves. To be bit-exact, the core buffers the epoch and runs
forward then reverse passes, including scipy's 27-sample odd padding and `zi·x0` initial states. We
also measured the streaming alternative: causal filters cost nothing measurable once the feature
windows allow for the filter delay (0.4368 vs 0.4384). [`RTL_REPORT.md` §4; report §10.2]

**13. Why not use DSP blocks for the wide multiplies?**
A decision has 2 s of data and needs only 46 ms of processing, so throughput is irrelevant. The
72×72-bit products use slow shift-add multipliers (`mul_seq.v`), which saves DSPs and keeps timing
easy. Only the 48×36 filter multiply and one 27×27 square use DSPs: 10 of 80. [report §5]

**14. How do you get log-based features without a log unit?**
Every feature is monotone in a ratio A/B. Checking "feature ≥ threshold" becomes the exact integer
test A·2⁴⁰ ≥ C·B, with C precomputed in ROM, and 8 steps of binary search give the 8-bit code. One
exact integer square root remains, for the Pearson coupling feature. [report §5]

**15. What does "bit-exact" mean, and how did you prove it?**
- The integer golden model `hw_golden.py` is the contract.
- It agrees with the float software on the class of all 5,722 validation trials (99.8% of codes
  identical, the rest off by one).
- RTL, AXI wrapper, post-synthesis netlist and routed netlist match the golden model on every output
  (A/B pairs, 16 codes, 3 logits, class) for 10 test epochs.
- The silicon matched it on all 5,722 trials, twice.
[report §6]

**16. Why does the board report 0.4395, not 0.4384?**
- The bitstream keeps 1.0 s before the trigger. Two datasets put the stimulus at 1.1 s, so 543
  trials get 100 padded samples, and 6 of them change class.
- The board matched its golden expectation on every trial, so the difference comes from the input
  window, not the hardware.
- 0.4384 is the model's accuracy on native epochs.
[report §8]

**17. Why gain-balanced biquads, and why 20-bit input with LSB 2⁻¹⁰ µV?**
- scipy puts the entire gain (7.7·10⁻⁹ for delta) in the first section. That would underflow
  fixed-point arithmetic. Redistributing it keeps every partial cascade's peak at 1, and it is the
  same filter.
- At LSB 2⁻⁶ µV, input rounding alone flipped gamma-power codes. At 2⁻¹⁰ µV, filter error is about
  100× below one code step.
[report §5]

**18. Power is not measured. Why, and what do you expect?**
The figures are Vivado vectorless estimates: 0.148 W for the core and 1.576 W for the full system,
which the ARM dominates. The on-board measurement needs a USB power meter or a shunt; it is listed
as an open item. [report §7, §10.7]

**19. What was the hardest bug?**
On silicon, the app sometimes never answered. The JTAG server re-arms a reset-vector catch, which
halted the processor inside our startup loop while it cleared memory. The fixes:
- `startup.S` branches past the vector area;
- the load script does `rst -system` before `ps7_init`.
[`docs/board_bringup.md`]

## D. Toward a real device

**20. The model needs a stimulus trigger. Isn't that useless for real pain?**
That is the main open problem, and we measured it in gates:
- Causal (streaming) filters are free.
- A trigger may be about 50 ms early to 100 ms late.
- Finding the stimulus from the EEG alone failed with the detectors tried: a template matcher found
  12% of stimuli at 1 false alarm per minute, a learned sliding-window detector 18%.
- A continuous model on a sustained-heat dataset tracks ongoing pain within a person (r ≈ 0.2).

So the current core suits stimulus-controlled settings (assessment, research, a fixed probe), and
the continuous index is a research branch. [report §10.2, §11]

**20b. Why not run the pipeline on every overlapping 3 s window, with a "no stimulus" class?**
We tried this. The 16 features were computed every 50 ms on continuous recordings (1.09 M windows,
840 stimuli), and a learned "stimulus at this mark or not" detector was tested leave-one-person-out.
- It finds 18.4% of stimuli within ±50 ms at 1 false alarm per minute; the template matcher found
  12.0%.
- It tells "a stimulus happened near here" from quiet EEG well (AUC 0.81), but it can't time it
  (AUC 0.69 against windows 50 ms to 1.5 s off). The classifier needs the onset within about
  −50 to +100 ms.
- End to end, only 9.3% of stimuli are detected with the right grade.
[`outputs/learned_trigger/learned_trigger.json`; report §10.2]

**21. Why not just trigger the core periodically?**
We tested it on 123 people with continuous ratings: fake triggers every 1.5 s give outputs
unrelated to pain:
- median r 0.017 with the rating;
- 0.339 balanced against the heat level (chance 0.333);
- 82% "Low".

The model reads the response to a stimulus, and a fake trigger has none.
[`outputs/continuous_pain/fake_trigger_test.json`; report §11.2]

**22. Is r ≈ 0.2 on ongoing pain meaningful?**
It is weak, but it is beyond chance and beyond a clock. The block order is fixed, so time in the run
predicts the level. EEG still beats a time-only model in paired tests (null pass 64% vs 26%,
p = 0.003; the table's 61% is the main scoring, 64% the controls re-scoring), survives removing a time trend (r 0.18), and adds to the temperature (residual r 0.20).
It cannot tell who hurts more (between-person r ≈ 0). [report §11.2]

**23. Would more data fix it?**
Not for this kind of data and this head. The learning curve for the device's linear head is flat
(+0.2 points per doubling of training people). Bigger models gain about 1.3 points per doubling.
What helped was different information: the person's own level, from calibration (+7.2). [report §11.1]

**24. Why does averaging over several stimuli make it worse?**
The model follows trial-to-trial changes within a person (r 0.45) but not the person's overall
level (a level-only predictor scores 0.36). Laser intensity changes from trial to trial, so
averaging blurs what the model sees. It helps a little only for a repeated, identical probe.
[report §11.1]

**25. How would calibration work on the device?**
- At the start of a session the person rates 20 stimuli, about 4–18 minutes.
- Three bias values are fitted off-device (the ARM could do it) and written to the classifier's bias
  registers.
- The RTL change is to make the bias ROM writable.
[report §12]

## E. Data, ethics and the live demo

**26. Where does the data come from, and is it allowed?**
- Nine public OpenNeuro laser-pain datasets from Zhao et al. 2025 (678 people, 28,452 rated
  trials).
- ds008349 (CC0) for ongoing pain.
- Live recording with the lab's amplifier is covered by the lab's existing ethics approval; any
  stimulus must be one the approval covers.
[report §3.1, §11.4]

**27. Is the live demo safe?**
- The ANT Neuro eego is a CE-marked medical amplifier with an electrically separated USB port.
- The laptop and FPGA only receive data over the network; there is no electrical path to the person.
- A custom analog front end (ADS1299) stays design-only, because recording a human with it needs
  galvanic isolation and a safety case.
[`docs/live_demo.md`]

**28. What does the live demo prove, and what not?**
- **It proves** that a real person's EEG goes through the board in real time, with the ARM doing the
  preprocessing and the FPGA classifying, and that the run is checked exactly at the end: the sample
  hash equals Python, and every result equals the golden model.
- **It does not prove** a pain reading. Without a laser stimulus, the class is not a calibrated pain
  grade.
[`docs/live_demo.md`]

**29. Your lab uses ICA cleaning and 64 channels. Your device doesn't. What does that cost?**
- *Without ICA:* 0.4280 (−1.0, inside noise).
- *Automatic ICA with ICLabel:* 0.4427–0.4460, also inside noise.
- *On the lab's raw recordings:* the ARM chain is roughly on par with the lab-processed epochs on the
  same trials.
[report §10.3]

## F. Reflection

**30. What would you do differently?**
- Measure feature transfer to new people before writing RTL; the early hardware fixed the wrong
  features.
- Run the memorisation test in week one.
- Plan for board failure: keep everything verifiable without the board, which is what saved the
  timeline when the first Zybo was dead.
