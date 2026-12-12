# Viva cheat sheet (plain language)

Read this the night before. For the detailed, citation-style answers, see `docs/viva_prep.md`.
Slide numbers refer to the animated deck.

---

## 1. The whole project in 60 seconds

> People in pain can't always tell us. Their brain signals can. We took public EEG recordings of 678 people
> getting a laser pulse and rating the pain. We trained a very small model that looks at **three electrodes**
> (Cz, C3, C4) and says **Low, Moderate or High** pain. Then we built that model on an **FPGA** (a Zynq-7010)
> and proved the chip gives **exactly the same answer as the software** on all 5,722 test trials.
> Accuracy is **0.4384** where pure guessing gives **0.333**, measured on people the model never saw.

If you freeze, say this paragraph. It is complete.

---

## 2. Numbers to remember

| What | Number |
|---|---|
| People / datasets / rated trials | 678 / 9 / 28,452 |
| Split (train / validation / test) | 406 / 136 / 136 people. Test never touched |
| Validation trials | 5,722 |
| Accuracy (3 grades, unseen people) | **0.4384** (guessing = 0.333, so +10.5 points) |
| "Severe or not" | 0.6175 (not built on the chip) |
| Chip vs software | 5,722 / 5,722 identical |
| Features | 16 (picked from 599). 12 use Cz |
| Time to decide | 46 ms at 50 MHz (2.31 million clock cycles) |
| FPGA use | 30 % of logic (5,323 LUTs), 22.5 / 60 BRAM, 10 / 80 DSP |
| Power | 0.148 W core. **Estimate only**, not measured |
| Live test on board | 145 / 145 results correct, 1,000 samples/s |
| Calibration (20 stimuli) | 0.4589 → 0.5256 (+7.2 points) |
| Laser power alone (no EEG) | 0.4758. EEG adds +1.88 on top |
| Without the AR features | lost 0.73 points (inside noise) |
| Noise in our numbers | about ±0.7 points (so differences under 1.5 are not real) |
| Board accuracy | 0.4395 (not 0.4384, see Q20) |

**Never say 0.4459.** That is a different model we did not build.

---

## 3. Words you must be able to explain simply

- **EEG**: tiny voltages from the scalp, measured with electrodes. Microvolts.
- **Electrode (Cz, C3, C4)**: sensor positions. Cz is the top of the head, C3 and C4 are left and right of it.
- **Epoch**: the 3-second slice we look at: 1 s before the laser, 2 s after.
- **Trigger**: the marker saying "the laser fired now". The model needs it.
- **N2 / P2**: a dip and then a peak in the brain's response about 0.2 to 0.4 s after the laser. Bigger swing, more pain.
- **Feature**: one number we measure from the epoch (a peak height, the power in a frequency band…). We use 16.
- **Filter / zero-phase**: a filter removes drift and noise but delays the signal. Running it forward and then backward cancels the delay.
- **Quantizer / 8-bit code**: squeezing each feature into a whole number from 0 to 255 so the chip uses only integers.
- **Linear model**: multiply each number by a weight, add up, biggest total wins. No hidden layers.
- **FPGA**: a chip you "wire up" yourself. We wired a fixed circuit that does the whole job.
- **RTL / Verilog**: the hardware description we wrote.
- **Golden model**: a Python program that does *exactly* what the chip does, number for number. The reference.
- **Bit-exact**: chip output equals golden model output, every single bit.
- **Balanced accuracy**: average of the accuracy on each grade. Stops "always say Moderate" from looking good.
- **Chance level**: what random guessing scores. 0.333 for three grades, 0.5 for two.
- **Unseen / held-out people**: nobody from the test group was ever used to train.
- **Calibration**: a few rated stimuli from one person to adjust the model to them (only 3 numbers change).
- **ARM (PS) and FPGA fabric (PL)**: the Zynq has both. The ARM cleans the signal, the FPGA classifies.
- **ILA**: a built-in "logic analyser" that records the chip's internal signals. We used it to see the result being computed.
- **LUT / BRAM / DSP**: the FPGA's logic cells, memory blocks, and multiplier blocks.
- **ICA / re-reference**: cleaning steps the lab used for training data (remove eye blinks, average across all channels).

---

## 4. Slide by slide: what to say and what they may ask

**1. Title.** Names, mentor, SCEE. Four headline numbers.

**2. Objective.** *Why pain from EEG?* People who can't report pain (sedated, anaesthetised, small children).
*Why three grades?* Low <4, Moderate 4 to <7, High ≥7 on the 0 to 10 scale; simple and useful.

**3. Why it's hard.** Brains differ, ratings are subjective, laser power already predicts rating, lab data is cleaner than a device's,
needs a stimulus time, tiny signals.

**4. Data.** *Where from?* Nine public OpenNeuro laser datasets (Zhao et al. 2025). *Is the test fair?* Yes, people are split, not trials.
*What's the test set?* 136 people, locked, never scored. All numbers are on the validation people.

**5. Electrodes.** *Why only three?* Feature selection picked them; a 14-electrode montage gave no gain and overfitted.
*Why Cz?* The laser response is biggest at the top of the head. Twelve of the 16 features use Cz.
*Is the novelty real?* A three-electrode pain grade on an FPGA, proven identical to software. We found no other FPGA pain
classifier in our literature search (say "we did not find one", not "none exists").

**6. Signal.** Three traces, laser at t = 0. These are illustrative traces, not real recordings.

**7. Cleaning to 16 codes.** Raw → band filter forward (delayed) → backward (delay cancels) → read peaks and windows →
band powers → 8-bit codes. Again: the traces are synthetic, the steps are the real ones.

**8. Model.** 16 codes × weights, add, biggest wins. 48 multiply-adds. No softmax.

**9. System.** Amplifier → laptop (just forwards) → ARM (reference, notch, format) → FPGA (classify). The board only receives data; no electrical path to the person.

**10. RTL.** Buffer, one shared filter used nine times (band × channel), feature block, quantizer, classifier, controller.

**11. Design choices.** Same filter as training, no log/divide, enough input precision, slow cheap maths (time is plentiful).

**12. Verification.** Same reference checked against software, simulation, synthesised design, and the real chip. All matched.

**13. Implementation.** 30 % logic, 10 DSPs, +7.28 ns spare timing at 50 MHz, 46 ms per decision. Power is a Vivado estimate.

**14. ILA capture.** Real capture from inside the chip: the 48 multiply-add steps then the result pulse. Class changed to High.

**15. Board results.** 5,722 / 5,722 identical; live path 145 / 145; 1,000 samples per second.

**16. Comparison.** Papers report 80 to 95 %, but they are mostly two-class (chance 50 %), small, or within one group of people. Ours: three classes, new people.

**17. Toward a device.** Needs a trigger today. Calibration helps (+7.2). Ongoing pain: weak tracking within a person (r ≈ 0.2).

**18. Spec table.** Five met, one open (no stimulus marker).

**19. Next.** On-device calibration, streaming core, own front end later (safety first).

---

## 5. Likely questions, with simple answers

### Accuracy
**Q1. 44 % is low. Why is it good?**
Guessing gets 33 %. We are at 44 % on people the model has never seen, with three electrodes and a tiny model.
Many papers show bigger numbers, but with two classes or within the same people.

**Q2. Papers say 90 %. Why not you?**
Different test. Two classes means chance 50 %. Within-person or one small group is easier. When papers test on new
groups, they also drop (73 % → 68 % → 60 %). Ours is three classes on new people.

**Q3. What is balanced accuracy?**
Average accuracy across the three grades, so every grade counts equally. Always guessing "Moderate" gets 43.7 %
plain, but only 33.3 % balanced.

**Q4. Did you use the test set?**
No. It was locked on day one and never scored.

**Q5. Is it just learning laser power?**
Laser power alone gives 0.4758 and our EEG model adds 1.88 points on top. The chip never sees laser power.

**Q6. How sure are the numbers?**
About ±0.7 points of noise, so we ignore differences under 1.5 points.

**Q7. How many people exactly in the validation test?**
136 people, 5,722 trials.

### Model
**Q8. Why not deep learning / LSTM?**
We tried. Every model type landed in the same 44 to 49 % band. The limit was the information in the features, not the model.
The simple linear model is also what hardware does best.

**Q9. How did you choose the 16 features?**
From 599 candidates, using only training people. The brain-response peaks (N2, P2) and delta power worked better than the
alpha/beta/theta bands the first hardware used.

**Q10. Why drop the AR features?**
They gained only 0.73 points (inside the noise) but needed a matrix solver on the chip.

**Q11. What does "memorisation test" mean?**
We let a big model train until it knew the training trials: 99.99 % there, 40.4 % on new people. That told us the
features, not the model, were the problem. So we rebuilt the features.

### Hardware
**Q12. Why an FPGA? A microcontroller could do this.**
Honest answer: yes, it could. The FPGA gives fixed timing, exact equality with the trained model, low power, and room for
a streaming version. The goal was proving equivalence, not raw speed.

**Q13. What does bit-exact mean and how did you prove it?**
Chip output equals the golden model output exactly. We checked RTL simulation, the synthesised and routed designs, and
the real chip on all 5,722 trials, twice.

**Q14. Why forward-backward filtering in hardware?**
The model was trained that way. Features depend on timing, and a one-way filter delays it. We buffer the 3 s epoch and run
the filter both ways.

**Q15. How do you do log and divide without those units?**
Each feature is a ratio A/B. "Feature ≥ threshold" becomes A × 2⁴⁰ ≥ C × B, which is integer only. 8 yes/no steps give the code.

**Q16. Why not use many DSP blocks?**
We have 2 seconds per decision and need 46 ms, so slow shift-and-add is enough. Only 10 of 80 DSPs used.

**Q17. Why 20-bit input?**
With coarser input, small rounding changed some codes. We tested and chose a precision where the error is about 100 times
below one code step.

**Q18. Clock and timing?**
50 MHz. Timing met with 7.28 ns to spare. About 5 MHz would already be enough for real time.

**Q19. Power?**
0.148 W for the core, from a Vivado estimate. We did not measure it on the board (needs a power meter). Say so plainly.

**Q20. Board accuracy is 0.4395 but you quote 0.4384. Why?**
Two datasets put the laser at 1.1 s instead of 1.0 s, so some trials were padded and 6 changed class. The board matched
its own expected answer every time. So it's the input window, not the hardware.

**Q21. What was the hardest problem?**
The first board was dead on arrival. We verified everything without it. On the replacement, the debugger kept stopping
the processor in our startup code. We fixed it by jumping past the vector area and resetting the system first.

**Q22. How does the live path work?**
Amplifier → laptop → UART → ARM (reference, notch filter, format to 20-bit) → AXI → FPGA. Tested on recorded raw EEG:
145 / 145 results correct, every sample checked by hash.

### Real device
**Q23. It needs a trigger. Isn't that useless?**
It limits it today, and we say so. It fits controlled settings (a known stimulus). We tried detecting the stimulus from EEG
alone: only about 18 % found at 1 false alarm per minute. That is future work.

**Q24. Why not just fire the model every second?**
We tested it. Fake triggers give results unrelated to pain (r 0.017), because the model reads the response to a stimulus.

**Q25. What is calibration?**
The person rates 20 stimuli, we adjust 3 bias numbers, accuracy goes 0.4589 → 0.5256. On the chip, only 3 registers change.

**Q26. Ongoing pain?**
Weak but real tracking within a person (r ≈ 0.2, 31 new people). It can't tell who hurts more. Research direction only.

**Q27. Did you test with a real person / the lab amplifier?**
Not yet. The software bridge passed with a simulated amplifier, and the board ran on recorded raw EEG. Say: "the live
run with the lab amplifier is pending". The amplifier is a certified medical device with electrical isolation, ethics
approval for lab recording is in place.

**Q28. Safety?**
The board only receives data; there's no electrical path to the person. Our own analog front end is design-only until isolation
and a safety case exist.

**Q29. More data?**
Not much help for this model: it gains about 0.2 points per doubling of training people. What helped was information
about the individual (calibration).

**Q30. Lab data had 64 channels and cleaning. Your device has 3?**
We measured it: without ICA −1 point (inside noise); with automatic ICA same; with three electrodes and a different
reference −3.3, recovered by refitting the model's stored numbers.

### Honesty / reflection
**Q31. What are the limitations?**
Needs a stimulus marker; accuracy is modest; power not measured on the board; no live run with a person yet; a
three-class result is not a clinical measurement.

**Q32. What would you do differently?**
Test feature quality on new people before writing hardware; run the memorisation test in week one; plan for the
board failing.

**Q33. Who did what?** *(fill in yourselves, then agree before the viva)*
Suggested split to settle between you: data and model training / hardware and verification / board and live path.

---

## 6. Tricky ones and how to answer calmly

- **"Is this clinically usable?"** No. It is a research prototype and a proof that a verified pain classifier fits on a small FPGA.
- **"Your traces are fake."** The traces on slides 6 to 7 are illustrative and labelled so. The processing steps and the model are real.
- **"Huang 2013 reports 86 % on laser pain."** Two classes (chance 50 %); 86.3 % is within-person, 80.3 % across people. We
  only read the abstract, so we don't know the number of subjects.
- **"Why 'novel'?"** Say: "In our literature review we did not find an FPGA pain classifier." Not "there is none".
- **"Why is Cz important?"** Standard EEG knowledge: laser responses are largest at the vertex. We also measured it: 12 of 16 chosen features use Cz.
- **"Why is accuracy lower after you removed things?"** It isn't. The change was 0.73 points, which is inside the noise.
- **"What if the test set were used?"** Then the numbers would be optimistic. We kept it untouched on purpose.
- **"Cao et al. reference?"** It is an unpublished manuscript whose venue we still have to confirm.

---

## 7. If you don't know an answer

Say: *"I don't remember that exact number, but it's in our report. What I can tell you is …"* and give the idea. Never guess
a number. Reports: `docs/report/report.md`, `RESULTS.md`, `RTL_REPORT.md`.

## 8. Five minutes before you start

- Open the deck: `docs/animated/mtp_animated_deck.html` (press F for full screen). Backup: `mtp_animated_deck.pptx`.
- Keep the written report open for any exact number.
- Say names, mentor and SCEE clearly on slide 1.
- Rehearse the 60-second summary once, out loud.
