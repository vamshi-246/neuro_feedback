# Pain classification: what was tried, what worked, what did not

All numbers below are **balanced accuracy on held-out subjects** — people no model
ever trained on — using one locked subject split
(`outputs/all9_full/all9_pain_lstm_final_seed20260726.pt`), 678 participants and
28,452 trials across nine OpenNeuro datasets. The test split was never touched;
every figure is validation.

Balanced accuracy is used throughout rather than plain accuracy because the classes
are uneven. A model that always answers "Moderate" scores **43.7% plain accuracy**
while learning nothing; the same model scores **33.3% balanced**, which is chance for
three classes. Plain accuracy hides failure, balanced accuracy does not.

## Headline

| | balanced accuracy |
|---|---|
| chance (3 classes) | 0.3333 |
| starting point (channel-averaged alpha/beta/theta LSTM) | 0.4479 |
| **current best** (rich features, score model, tuned cut points) | **0.4856** |

Feature work then closed at **0.4503 dataset-macro / 0.4952 pooled** (16 columns chosen
from a 599-column pool, tuned gradient boosting), and three pivots were run on top of
that configuration rather than on top of a fresh default:

| pivot | what it changes | result |
|---|---|---|
| **severe-pain detection** (rating >= 7) | the question | **0.6738 pooled / 0.6039 dataset-macro**, full coverage |
| **per-user calibration** | what the model knows about the user | **+7.9 points** three-class, **+4.5** severe, from 51 numbers per user |
| **hardcoded 16-column extractor** | the silicon, not the accuracy | 16 columns beat all 599; no AR solver; 8-bit safe |

Details in [After the report: three pivots](#after-the-report-three-pivots). Read the
margin above chance, not the raw number: a two-class task starts at 50%.

Seven changes were tested. **One worked.**

| change | result | verdict |
|---|---|---|
| Ordinal labels (Low < Moderate < High) | 0.4353 vs 0.4479 | worse |
| Per-channel input (4 electrodes kept separate) | 0.4567 vs 0.4479 | within noise |
| **Richer features (evoked potential, delta, gamma)** | **0.4750 vs 0.4479** | **+2.7 points** |
| Predicting the 0–10 score, then binning | 0.4856 vs 0.4750 | within noise |
| 14-electrode montage instead of 4 | r 0.418 vs 0.403, tracking 89% vs 93% | no gain |
| MVAR (directed connectivity) | 0.4753 vs 0.4803 | slightly worse |
| Training on one dataset instead of pooling | −2.69 points average, lost on 7 of 9 | worse |

Noise on this validation set is roughly ±0.7 points, so anything smaller than about
1.5 points is not a real difference.

## The diagnosis that redirected the work

Early tuning kept landing near 45% regardless of what changed. A memorization test
settled why:

```
gradient boosting, deliberately unregularized:
    training   99.99%
    validation 40.4%
```

The features could separate training trials **perfectly** while transferring almost
nothing to new people. That ruled out the model, the labels, the split and the
training recipe in one step, and pointed at the feature set. Two unrelated model
families — a recurrent network and decision trees — then converged to the same
45–48% band, confirming it.

Supporting evidence:

- **Per-subject normalization made things worse** (0.4584 → 0.4283). Centring each
  person removes their average, and that average genuinely carries signal: subjects
  differ in how much pain they reported.
- **Within a single person the model barely discriminates.** Predicting that
  subject's own most common class scores 61.1% against the model's 40.6%. The model's
  real within-person advantage is about +3.9 balanced points.
- **Personalized calibration did not help** at roughly 15 calibration trials per
  person (0.4420 vs 0.4562 shared).

## The one change that worked

`feature_extraction.py` computed relative power for alpha, beta and theta only,
because `RTL/feature_vector_generator.v` line 15 concatenates exactly
`{alpha, beta, theta}`. That choice came from the hardware, not from what predicts
laser pain, and it omitted the best-established markers.

`rich_feature_extraction.py` rebuilds from raw signal: **194 features from 4
channels**, 41 per channel plus 30 cross-channel coupling values.

| group | per channel | what it adds |
|---|---|---|
| Evoked potential (N2/P2) | 8 | amplitude, latency and peak-to-peak of the vertex complex |
| Band power | 30 | five bands including **delta and gamma**, relative *and* absolute |
| Shape | 3 | Hjorth mobility, Hjorth complexity, spectral entropy |
| Coupling | (30 total) | band-limited correlation between channel pairs |

Measured contribution of each group alone:

| feature set | columns | balanced |
|---|---|---|
| OLD alpha/beta/theta | 36 | 0.4596 |
| shape only | 12 | 0.4310 |
| coupling only | 30 | 0.4369 |
| **evoked potential only** | **32** | **0.4711** |
| **delta + gamma only** | 48 | **0.4715** |
| everything | 194 | **0.4803** |

**32 evoked-potential columns beat all 36 alpha/beta/theta columns.** So do delta and
gamma alone. The three bands currently wired into the RTL are the weakest option
available.

### The evoked potential is real, and the windows were verified

Measured from the grand-average waveform with **no search window imposed**:

| channel | N2 | P2 | N2–P2 |
|---|---|---|---|
| Fz | −9.92 µV @ 243 ms | +7.74 µV @ 422 ms | 17.66 µV |
| **Cz** | −9.40 µV @ 221 ms | +9.06 µV @ 403 ms | **18.46 µV** |
| C3 | −6.04 µV @ 238 ms | +6.54 µV @ 439 ms | 12.57 µV |
| C4 | −8.06 µV @ 219 ms | +7.73 µV @ 405 ms | 15.80 µV |

Largest at Cz, which is the vertex maximum a laser-evoked potential must show. That
ordering was not imposed — all four channels ran through identical code. Amplitude
also rises with reported pain (Low 16.07 µV → Moderate 17.41 → High 22.78 at Cz).

## The uncomfortable result

**A single number describing the laser setting predicts pain better than all 36
original EEG features.**

| predictor | balanced |
|---|---|
| original EEG features (36 columns) | 0.4596 |
| **laser power alone (1 column, no EEG)** | **0.4758** |
| rich EEG features (194 columns) | 0.4803 |
| rich features + laser power | 0.4946 |

After the rebuild the EEG contributes **+1.88 points on top of** knowing the stimulus
intensity. Before it, it contributed nothing. That gain is the honest measure of what
the brain signal adds.

A related confound worth recording: in ds005280, trials marked `S 32` and `S 33` use
identical laser energies `[3.0, 3.5, 4.0]` but average **4.34 vs 5.89** rating. An
unmodelled experimental manipulation moves the rating by 1.5 points with no change in
stimulus, and no EEG feature can predict it.

## What the task itself can support

Same subjects, same split, EEG features only, laser power never used as a feature.
These figures are pooled balanced accuracy from 194 columns at library defaults, before
feature selection and tuning existed; the tuned versions are in
[Pivot 1](#pivot-1--ask-is-this-severe-instead-of-which-of-three-grades) and supersede
them.

| task | classes | chance | balanced | above chance |
|---|---|---|---|---|
| **Low vs High (Moderate dropped)** | 2 | 50% | **72.4%** | **+22.4** |
| **Severe or not (rating ≥ 7)** | 2 | 50% | **67.5%** | **+17.5** |
| Laser energy, lowest vs highest | 2 | 50% | 65.6% | +15.6 |
| Low / Moderate / High (current task) | 3 | 33% | 48.0% | +14.7 |
| Any pain (rating ≥ 4) | 2 | 50% | 63.2% | +13.1 |
| Laser energy, 3 levels | 3 | 33% | 43.0% | +9.7 |

Two findings here matter:

**Predicting the laser is harder than predicting the person.** Stimulus intensity
scores below subjective rating on both the 3-class and 2-class comparisons. The EEG
reflects the experience more than the physical stimulus — which is what a pain device
needs to be true.

**90% is not reachable on this task.** The best framing, on the easiest version of
the question, with 44% of trials discarded, reaches 72%. Predicting a stranger's
subjective rating from scalp EEG is an open research problem; the dataset's own
authors published it as a resource for that problem and report no accuracy figures.

## Score prediction

Trained on the 0–10 rating directly (`train_lstm_score.py`) rather than three classes:

| metric | value |
|---|---|
| correlation with true rating | r = 0.403 |
| mean absolute error | 1.80 rating points |
| within-subject correlation | 0.362 |
| **subjects tracked in the right direction** | **93% of 136** |
| training r vs validation r | 0.404 vs 0.403 (no memorization) |

Converted back to classes it scores 0.4856 — a tie with direct classification. Its
value is elsewhere: a number per trial, a per-person trend, and a confidence level.

**The cut points matter more than the model.** The identical score model scores
anywhere from **0.3348 to 0.4856** depending only on where the class boundaries are
drawn. The official 4/7 rule performs worst, because a regressor's predictions bunch
near the middle (spread 1.15 against a real spread of 2.39) and almost everything
lands in Moderate. Isotonic calibration made this worse, not better: shrinkage toward
the mean is the correct response to uncertainty, not a scaling error to undo.

## After the report: three pivots

The progress report closed the feature avenue. Four model families, 599 candidate
columns and four feature families had all landed in the same 44–49% band, and the
standing configuration — **16 columns selected from 599, tuned gradient boosting,
0.4503 dataset-macro / 0.4952 pooled** — was the ceiling of that approach.

Three pivots were then run *on top of that configuration*, not against a fresh
default. Each one is a different kind of change: pivot 1 changes the question, pivot 2
changes what the model is allowed to know about the user, pivot 3 changes nothing about
accuracy and everything about the silicon.

The three-class configuration reproduces to the digit inside the new scripts
(**0.4503 / 0.4952 / 0.4425**), so every row below is measured from the same anchor.

### Pivot 1 — ask "is this severe?" instead of "which of three grades?"

`severe_detection.py`. Same subjects, same locked split, EEG only, laser power never a
feature. Pool size *and* decision threshold chosen by subject-grouped CV inside the
training subjects; validation scored once per task.

| task | columns | chance | dataset-macro | pooled | plain | AUC | sens | spec | coverage |
|---|---|---|---|---|---|---|---|---|---|
| 3-class Low/Moderate/High (anchor) | 16 | 0.333 | 0.4503 | 0.4952 | 0.4425 | — | — | — | 100% |
| **severe, rating ≥ 7** | **8** | 0.500 | **0.6039** | **0.6738** | **0.6732** | 0.716 | 0.675 | 0.672 | **100%** |
| low vs high, Moderate dropped | 128 | 0.500 | 0.6994 | 0.7415 | 0.7419 | 0.796 | 0.702 | 0.781 | 55% |
| any pain, rating ≥ 4 | 16 | 0.500 | 0.6153 | 0.6483 | 0.6405 | 0.701 | 0.630 | 0.667 | 100% |

Against the untuned 194-column figures in the report, the winning recipe adds **+1.8
points to low-vs-high** (72.4 → 74.2 pooled) and **+1.6 to any-pain** (63.2 → 64.8),
and leaves **severe unchanged** (67.5 → 67.4). So most of the jump from 44% to 67% is
the reframing, not the recipe.

**Two things have to be said plainly about that jump.**

A two-class task starts at 50%, so the honest comparison is the margin above chance:

| task | above chance |
|---|---|
| low vs high (45% of trials discarded) | **+19.9** |
| 3-class Low/Moderate/High | +11.7 |
| any pain ≥ 4 | +11.5 |
| severe ≥ 7 | +10.4 |

Severe detection is **not** a better-informed model than the three-class one — on
dataset-macro it is marginally *less* above chance. What it is, is a far more useful
one: 67% correct with a real 0.675/0.672 sensitivity/specificity pair is a state a
device can act on, where 44% across three grades is not. Low-vs-high scores highest by
a wide margin and is the only row that genuinely reads more information out of the EEG,
but it buys that by **refusing to answer on 45% of trials**, which a device cannot do.

Severe detection is the row worth shipping: full coverage, no abstention, and the
threshold is a single tunable knob. The validation operating curve, for the record:

| cut | sensitivity | specificity | pooled balanced |
|---|---|---|---|
| 0.40 | 0.781 | 0.508 | 0.6445 |
| **0.50** (chosen inside training) | **0.675** | **0.672** | **0.6738** |
| 0.60 | 0.571 | 0.761 | 0.6659 |

One gap this exposed and closed: the pool-size search originally stopped at 64 columns,
and the whole 599-column pool then scored *higher* on validation for the severe task
(0.6310 vs 0.6039). The grid was widened to include 128, 256 and all 599 — and CV,
seeing all of them, still chose **8**. The validation preference was noise. Keeping 8
is the protocol working, not the protocol losing.

### Pivot 2 — a private head per user, over the same frozen 16 features

`personalized_head.py`. This is the largest effect in the project and the only change
that improves the standing three-class task itself.

The body never moves: the same 16 columns, the same standardization, the same tuned
gradient boosting. Only a small linear layer on top is personal, fitted on that user's
first *N* trials with an L2 penalty pulling it back toward the shared layer — which is
the whole mechanism by which ten trials help instead of overfitting. Scored on trial 81
onward for every user, so the *N* columns are comparable and no arm is scored on a trial
it calibrated on.

Shrinkage strength chosen on the 29 training-origin deep users (each with the shared
model refitted without them, so "no calibration" is not flattered), then applied
unchanged to the **12 validation-origin users the shared model never saw**. Those 12
are the result:

| arm | numbers per user | N=0 | N=20 | N=40 | N=60 | N=80 |
|---|---|---|---|---|---|---|
| *3-class* shared model | 0 | 0.5317 | 0.5317 | 0.5317 | 0.5317 | 0.5317 |
| bias only | **3** | 0.5674 | 0.5897 | 0.5887 | 0.5899 | **0.6037** |
| **head only (16→3)** | **51** | 0.5674 | 0.5708 | 0.5969 | **0.6104** | 0.6064 |
| blended (+ shared probabilities) | 60 | 0.5476 | 0.5751 | 0.5963 | 0.6184 | 0.6149 |
| *severe ≥ 7* shared model | 0 | 0.7573 | 0.7573 | 0.7573 | 0.7573 | 0.7573 |
| bias only | **2** | 0.7486 | 0.7725 | 0.7703 | 0.7819 | 0.7818 |
| **head only (16→2)** | **34** | 0.7486 | 0.7759 | 0.7903 | **0.8022** | 0.7958 |
| blended | 38 | 0.7526 | 0.7795 | 0.7896 | 0.7911 | 0.7907 |

**Three-class: +7.9 points** (0.5317 → 0.6104) from 51 numbers and 60 calibration
trials. **Severe: +4.5 points** (0.7573 → 0.8022), so *pivots 1 and 2 together put a
user-calibrated severe-pain detector at 80%.* Severe pays for itself from 20
calibration trials and beats the shared model for 8 of the 12 users; three-class pays
from 10 trials and beats it for 9 of 12. The 29 training-origin users agree (+7.3 and
+3.3), which is what makes the effect believable on a group of twelve.

**The finding that matters for the hardware is the first row of each block.** Retraining
only the output offsets — **3 numbers per user, 2 for the binary task** — captures
+7.2 of the three-class +7.9 and +2.5 of the severe +4.5. Not a weight in the model
moves; the device stores two or three numbers per person and adds them. If the
calibration wizard has to be cheap, that is the version to build.

Note the N=0 column: the linear head alone already scores 0.5674 against the gradient
boosting model's 0.5317 on these deep users. On 16 features, with no personalization at
all, a 51-number linear layer is not worse than a 13,000-parameter tree ensemble.

**The caveat that belongs with these numbers:** they are per-user balanced accuracy on
12 users with ≥120 trials, which is not the same population as the 0.4503 dataset-macro
figure and must not be compared to it directly. The comparison inside the table — same
users, same scored trials, calibration on or off — is the valid one.

Where the 0.5317 baseline comes from, since it sits above the 0.4952 headline while
being the *same model on the same locked split*:

| scored on | balanced |
|---|---|
| dataset-macro, all 5,722 validation trials — the headline | 0.4503 |
| pooled, same trials | 0.4952 |
| per-subject, averaged over all 132 validation subjects | 0.4349 |
| per-subject, the 12 deep subjects, all their trials | 0.5552 |
| per-subject, the 12 deep subjects, trials 81+ — the calibration baseline | 0.5317 |

The third row is the one that settles it. Switching to per-subject averaging on the
*full* validation set gives 0.4349 — **lower** than 0.4503 — so the averaging is not
what inflates the number. The whole gap is which twelve subjects: only subjects with
≥120 trials can be calibrated at all, and every one of them lives in ds005285 (0.5193)
and ds005473 (0.5935), the two datasets the model already handles best, against 0.4527
across the other seven. Chance level is not the explanation either — 11 of the 12 have
all three classes in their scored block, so mean chance is 0.347, not 0.333.

So `0.6104` means "61% on twelve favourable users", not "the model is now 61%". The
`+7.9` and `+4.5` deltas survive this, because they are measured within that same
subsample with calibration as the only thing that changes. Whether the gain holds on
ordinary subjects is untested and needs a lower depth requirement to answer.

### Pivot 3 — hardcode the extractor, and cost it for silicon

`hardcoded_16.py`. No accuracy is expected here; the point is to prove the short list is
free to adopt and to say exactly what the device has to compute.

| feature set | columns | dataset-macro | pooled | plain |
|---|---|---|---|---|
| *3-class* everything in the pool | 599 | 0.4325 | 0.4866 | 0.4479 |
| **the fixed list** | **16** | **0.4503** | 0.4952 | 0.4425 |
| no-MVAR list, reselected on training | 16 | 0.4529 | 0.4836 | 0.4371 |
| the fixed list, 8-bit quantized | 16 | 0.4481 | 0.4973 | 0.4436 |
| *severe* everything in the pool | 599 | 0.6310 | 0.6812 | 0.6830 |
| **the fixed list** | **8** | **0.6039** | 0.6738 | 0.6732 |
| no-MVAR list, reselected on training | 8 | 0.6099 | 0.6718 | 0.6728 |
| the fixed list, 8-bit quantized | 8 | 0.6076 | 0.6778 | 0.6784 |

Three results, all of them permissions rather than gains:

**16 columns beat 599 by 1.8 points**, confirming the earlier finding from the other
direction. Computing more is not merely wasteful here, it is worse.

**The autoregressive solver can come out.** Two of the sixteen three-class columns are
MVAR parametric power, which needs a least-squares AR fit per trial — the most expensive
item on the list by a wide margin. A no-MVAR list of the same length, selected on
training rows only, scores **+0.26 points** — it replaces them with two band ratios and
Hjorth mobility, all of which are subtractions and differences of numbers already
computed. The severe list contains no MVAR column at all.

**8-bit fixed point is safe.** −0.22 points on the three-class task, +0.37 on severe;
both inside noise. Bounds are fitted per column on training rows only, and are written
into `outputs/pivots/hardcoded_features.json` for the RTL to use directly. Fifteen of
the sixteen columns are **signed**, so the unsigned power quantizer cannot be reused.

The manifest for the shippable configuration — severe detection, eight columns:

| # | column | channel | primitive |
|---|---|---|---|
| 1 | `Cz:delta:w0:log_absolute` | Cz | delta power, 0.00–0.30 s, log |
| 2 | `Cz:erp_erp_rms` | Cz | RMS of the 1–30 Hz waveform, 0.00–0.60 s |
| 3 | `Cz:theta:w0:log_absolute` | Cz | theta power, 0.00–0.30 s, log |
| 4 | `Cz:erp_n2p2_amplitude` | Cz | N2–P2 peak-to-peak, 0.15–0.55 s |
| 5 | `C4:delta:w0:log_absolute` | C4 | delta power, 0.00–0.30 s, log |
| 6 | `Cz:erp_p2_amplitude` | Cz | P2 peak, 0.30–0.55 s |
| 7 | `C3-C4:delta:coupling` | C3–C4 | delta-band correlation |
| 8 | `C3:delta:w0:log_absolute` | C3 | delta power, 0.00–0.30 s, log |

What that costs, in full:

- **3 electrodes, not 4.** Neither list uses **Fz** for anything. Cz carries five of the
  eight columns.
- **2 bands: delta (1–4 Hz) and theta (4–8 Hz).** Alpha, beta and gamma appear nowhere
  in the severe list — and the three bands currently in
  `RTL/feature_vector_generator.v` are alpha, beta and theta, of which only theta
  survives.
- **4 time windows**: 0.00–0.30, 0.00–0.60, 0.15–0.55, 0.30–0.55 s.
- **3 evoked-potential values**, one of them a peak search.
- **1 correlation**, one channel pair, one band.
- **No AR solver, no FFT beyond two bands, no coupling matrix.**
- **7 of 8 columns signed.**

## Reference-mismatch cost (Phase 5, measured 2026-11-20)

`scripts/hardware/reference_mismatch.py`; numbers in `outputs/reference_mismatch/reference_mismatch.json` and
`reference_mismatch_golden.json`. Training labels come from the 406 training subjects (16,930 trials); scores are on
the 136 validation subjects (5,722 trials), dataset-macro balanced, through the 8-bit hardware path. The test split
was not loaded.

**Question.** The training data are average-referenced: training "Cz" is Cz minus the mean of 32-64 scalp channels.
**Scope:** with a full-cap lab amplifier (the planned live path) the PC forms that same average before picking
Cz/C3/C4, so nothing here applies to it. The question is for a future device that physically has only three
electrodes plus a reference (such as an ADS1299 wearable), which can't form the average. How much accuracy does
recording against a physical reference cost, for the 16 features the hardware already computes?

**Method.** Linked-mastoid re-referencing is exact from the stored data, because the average is subtracted from every
channel alike: `Cz_avg - mean(M1, M2)_avg = Cz_raw - mean(M1, M2)_raw`. The reference pair per dataset:
- M1/M2 for ds005285, ds005286 and ds005291;
- TP9/TP10 for ds005280, ds005289 and ds005473;
- TP7/TP8, the nearest temporal sites (no mastoid channel recorded), for ds005284, ds005292 and ds005293.

The same 16 features and the same fitting code (`export_deployment.fit_head`, `fit_uint8_bounds`) are used throughout.
Only the reference changes. The cleaning already in the `rerefer` derivative is kept (ICA, `RTL_REPORT.md` §9.2), so
this measures the reference part of open issue 2, not the cleaning part.

| condition | all 9 datasets | 6 true-mastoid datasets | same class as shipped model |
|---|---|---|---|
| shipped model, average reference (sanity) | 0.4384 | 0.4450 | 100% |
| control: head refitted here, average reference | 0.4384 | 0.4450 | 100% |
| **shipped model fed mastoid-referenced input (no retrain)** | **0.4051** | **0.4043** | 66.1% |
| **head + 8-bit bounds refitted on mastoid-referenced training data** | **0.4438** | **0.4449** | 83.4% |

- **The control reproduces the shipped model trial for trial.** Features recomputed from `data_cache/` plus the
  rebuilt training split give exactly the deployed weights' predictions. This validates the pipeline without the
  original archives.
- **Without retraining, the reference change costs 3.3 points** (4.1 on the true-mastoid datasets). That is past the
  ~1.5-point bar for a real difference. The ERP features move most in scale (on one ds005285 subject, N2-P2 rose from
  42 to 59 uV), which pushes codes into the wrong bins.
- **Refitting the head and bounds on mastoid-referenced training data removes the cost.** 0.4438 vs 0.4384 is inside
  noise; read it as "no measurable cost", not as a gain. Same 16 features, so no reselection.
- **Hardware, ROM-only change, verified at golden level.** The refitted thresholds and weights pass the RTL width
  asserts. The bit-exact integer model on mastoid-referenced validation epochs agrees with the float refit on 100% of
  5,722 trials (0.4438). No input sample reaches the +-512 uV clip under either reference. The refit model was built in
  memory only: `RTL/mem/` and `deployment_model.json` are unchanged, and the shipped model is still the
  average-reference one.
- Per dataset (refit vs shipped@avg) the TP7/TP8 proxy datasets go both ways (ds005284 +8.5, ds005292 -1.2, ds005293
  -2.3 points), so the 6-dataset column is the cleaner estimate.

**Still open:** the cleaning half. A raw device stream also lacks the ICA cleaning these derivatives carry. Measuring
that needs the pre-ICA derivatives, which this project hasn't downloaded.

## ICA cleaning cost, and the live preprocessing chain (measured 2026-11-20)

`scripts/live/ica_cleaning.py`; numbers in `outputs/ica_cleaning/ica_cleaning.json`, learned marker in
`outputs/ica_cleaning/marker.json`. All scores: shipped model, 8-bit hardware path, the 136 validation subjects
(5,722 trials), dataset-macro balanced. The test split was not loaded.

**What the lab did.** From the lab's script on OpenNeuro (`code/preprocessing_*.m`), the chain is:
1. 1-100 Hz band-pass and 48-58 Hz notch;
2. epoch -1..2 s and baseline;
3. **manual** bad-trial deletion and bad-channel interpolation;
4. extended-Infomax ICA, then **manual** rejection of artefact components;
5. **30 Hz low-pass**, then average reference, giving `rerefer` (our training data).

OpenNeuro also publishes `derivatives/mark_ica`: the same epochs after ICA, with the rejected components marked but
not yet removed (on average 10.1 of 32-64 per subject). That makes it possible to rebuild every variant below
exactly.

| Version of Cz/C3/C4 | Dataset-macro | Same class as training data |
|---|---|---|
| `rerefer` (training condition) | 0.4384 | 100% |
| lab chain reproduced by this script (lab marks removed, 30 Hz low-pass, average reference) | 0.4391 | 99.7% |
| **no ICA**: lab filters and average reference, no component removed | **0.4280** | 83.6% |
| no ICA and no 30 Hz low-pass: 1-100 Hz and notch, average reference only | 0.4460 | — |
| no ICA, trials with any \|x\| > 100 uV rejected | 0.4280 on the 99.8% of trials kept | — |
| our learned marker on the lab's own ICA decomposition | 0.3930 | 70.7% |
| our learned marker, live-style ICA (own extended Infomax, fitted on 75% of a subject's trials, applied to the other 25%, 4-fold) | 0.3828 | 67.6% |
| ICLabel, standard rule (remove if top class is not brain/other), lab's decomposition | 0.4379 | — |
| ICLabel, conservative rule (eye blink p > 0.8), lab's decomposition | 0.4327 | — |
| **ICLabel, standard rule, live-style ICA** (18.8 components removed on average) | **0.4427** | — |
| **ICLabel, conservative rule, live-style ICA** (3.3 components removed on average) | **0.4460** | — |

- **Reproduction check.** The median max difference from `rerefer` is 0.05 uV. ds005280 sub-190 is the exception:
  its published marks evidently don't match what was removed for `rerefer` (RMS difference 3.8 uV). Five more
  subjects differ by 1-2.7 uV.
- **Skipping ICA costs about 1 point** (0.4384 -> 0.4280), inside the ~1.5-point bar. Skipping the 30 Hz low-pass as
  well gives 0.4460. That is also inside noise; read it as "no measurable effect", not a gain.
- **Our learned marker is worse than no ICA**: -4.5 points on the lab's decomposition, -5.6 live-style.
  - It was learned from the lab's own manual marks on 36 training subjects: logistic regression over 10
    per-component features (topography, eye-proxy correlations, spectral slope, kurtosis, variance share,
    stimulus-locked SNR).
  - It agrees with the lab at subject-grouped-CV F1 0.68 (precision 0.64, recall 0.73). Gradient boosting reached
    0.71, not enough to change the conclusion.
  - Every wrong removal takes part of the evoked response with it, and 10 of the 16 features are ERP or low-band
    power at Cz. Its strongest cue, variance share, flags the large evoked components the lab kept.
- **ICLabel (mne-icalabel 0.10.0) is safe.** All four ICLabel variants score within noise of the lab's manual
  cleaning (0.4327-0.4460 vs 0.4384), including both live-style ones.
  - Both rules were fixed on the 36 training subjects before validation was scored
    (`outputs/ica_cleaning/iclabel_rules_vs_lab_training.json`).
  - ICLabel agrees with the lab's marks less than our marker does (best F1 0.48; the conservative rule has precision
    0.78 but removes only 3 components per subject against the lab's 10). Its mistakes evidently spare the evoked
    response.
  - Implementation note: as in EEGLAB's ICLabel, channels without a scalp position (the ECG channel in ds005280) are
    left out of the topography feature only.
  - Implementation note: mne-icalabel 0.10.0's default `backend="pytorch"` fails its own option check, so the
    script passes `backend=None`.
- **None of the cleaning choices is measurably different from the lab's.** The no-ICA, ICLabel and no-low-pass
  variants all sit inside the ~1.5-point noise bar around 0.4384. Only our learned marker was clearly worse.
- **Amplitude rejection does nothing here**, because the lab already deleted the bad trials by hand. A live stream
  has no such deletion, so the +-100 uV reject stays a sensible guard there.

**Live preprocessing chain this supports** (lab 64-channel cap -> PC -> board):
1. 1-100 Hz band-pass and 48-58 Hz notch, as the lab did.
2. Average reference over all scalp channels.
3. Pick Cz/C3/C4.
4. Scale to 20-bit / 2^-10 uV and stream with the stimulus trigger.
5. The 30 Hz low-pass is optional (no measurable effect).
6. Add a +-100 uV trial reject in place of the lab's manual trial deletion.
7. ICA is optional (no measurable gain). If used, fit extended Infomax on a calibration recording, mark components
   with **ICLabel using the conservative eye-blink rule (p > 0.8)**, and apply the fixed unmixing matrix per sample.
   It removes about 3 components and stayed within noise of the lab (0.4460 live-style). Never use the learned
   marker in `marker.json` for cleaning.

**Still not measured:** the lab's manual trial deletion and bad-channel interpolation, which happen before ICA. All
the variants above inherit them.

## Live preprocessing on the ARM, on raw recordings (measured 2026-11-20/21)

`scripts/live/arm_chain.py` (bit-exact reference), `ps_app/arm_chain.c` (the C the ARM runs);
`outputs/arm_chain/arm_chain_eval.json` (r >= 0.6) and `arm_chain_eval_r0.4.json` (r >= 0.4).

**Setup.** In the product, the amplifier feeds the Zynq ARM directly; in the lab, the laptop only forwards raw amplifier
frames. The ARM chain, all integer:
1. average reference as `N*x - sum`, for Cz/C3/C4 only (exact; filtering is linear, so only three channels need filtering);
2. 1st-order DC removal (0.078 Hz);
3. +-4 mV clamp;
4. 50 Hz notch (4 Hz wide);
5. conversion to the PL's 20-bit / 2^-10 uV samples.

The input stands in for an amplifier: the lab's raw continuous recordings (`derivatives/session_merged_data`), every
channel, unfiltered, unreferenced, resampled to 1 kHz, int24 at 2^-5 uV. Subset: 3 validation subjects per dataset
(the smallest files), 27 subjects.

**Bit-exactness.** `arm_chain.c`, compiled natively, equals the Python reference on every sample of all 24 locatable
recordings, about 46 million frames (`arm_chain.py ctest`).

**Locating the trials.** The lab's event latencies (`urevent`) drift away from the published continuous files part-way
through most recordings: early trials align at lag 0 with r > 0.9, later ones are off by thousands of samples. Only
ds005284 was consistent. Scored with those latencies, the chain looked like 0.3559 against 0.4831 on lab epochs; that
gap was misalignment, not the chain. Trials are therefore located from the data:
- every event marker of the continuous file is a candidate onset;
- the lab epoch is correlated with the raw stream (average reference, 1-30 Hz, central channels) at each candidate;
- a trial is kept if the best r clears a threshold and beats the runner-up by 0.1.

This uses EEG only, never labels or predictions. ds005285 matches nothing (0 of 480 trials), so its continuous files
evidently do not correspond to its epochs. ds005280 sub-020 also matches nothing.

| trial-location threshold | trials (subjects) | lab epochs | ARM chain on raw stream | + +-100 uV reject | same class |
|---|---|---|---|---|---|
| r >= 0.6 | 840 (23) | 0.4373 | **0.4545** | 0.4564 (1.0% rejected) | 87.1% |
| r >= 0.4 | 958 (24) | 0.4737 | **0.4459** | 0.4483 (1.1% rejected) | 84.6% |

**Reading.**
- On the same trials, the ARM chain on raw, unfiltered, uncleaned data scores between -2.8 and +1.7 points of the
  lab-processed epochs. No input sample saturates.
- These subsets are about 1/6 of the validation set, so the noise is larger than the usual +-0.7. Read the result as
  "roughly on par, no large loss", not as a precise delta.
- Located trials lean towards ones where raw and cleaned data agree; the looser threshold shows the direction of that
  bias is small.
- This is consistent with the earlier measurements (no ICA -1.0; no 30 Hz low-pass, no measurable effect).
- Not covered: bad-channel handling. Robust averaging that drops outlier channels gained points on ds005280 under the
  old misaligned scoring; it was not re-measured with located trials.

**On silicon (2026-11-20).** The C chain runs on the Zybo's ARM with raw frames streamed at 4 Mbaud: ds005284/sub-015
(16 trials, at link speed and paced at 1 kHz) and ds005473/sub-011 (129 trials) give every result bit-exact with the
golden model on the Python chain's output, the ARM's sample hash equal to Python's on all 1.99 M frames, and 0 UART
overruns. Real-time results appear <= 47-74 ms after the epoch ends. Details: `docs/board_bringup.md`,
`reports/board/arm_stream_*.json`.

## Toward a continuous device: causal filters and self-triggering (measured 2026-11-21)

Asked by the user after the deadline moved to 2026-12-02 (this overrides Phase 5's "at most one measurement").
"Continuous" is split into four measurable gates. Scripts: `scripts/hardware/causal_filter.py` (gates 1-2, locked
split, all 5,722 validation trials) and `scripts/live/self_trigger.py` (gates 3-4, the 27-recording continuous validation subset; 24 have
located rated trials, 840 trials in 15 h of EEG; ds005285 cannot be located). Outputs: `outputs/causal_filter/causal_filter.json`,
`outputs/self_trigger/self_trigger*.json`. Dataset-macro balanced accuracy, 8-bit hardware path; refits change
only head and bounds and are in memory only (nothing shipped changes).

**Gate 1: causal filters instead of zero-phase.** The six causal Butterworth bands delay the signal by their group
delay at band centre: delta 275 ms, theta 208, gamma 55, beta 49, ERP 29, broadband 19 ms. Epochs are prefixed with
a 1 s odd reflection so the filter starts as if it had been running.

| variant | validation | hardware change |
|---|---|---|
| zero-phase, shipped (control; refit here gives the same) | 0.4384 | none |
| causal, shipped weights and bounds | 0.3967 (-4.2) | forward-only filter |
| causal, head + bounds refit | 0.4250 (-1.3, borderline) | + ROMs |
| causal, all windows 120 ms later (D picked on training subjects), refit | **0.4344** (-0.4) | + window constants |
| causal, each band advanced by its own group delay, refit | **0.4368** (-0.2) | + per-band window offsets |

Causal filtering costs nothing measurable once the windows allow for the filter delay. With D = 120 the result is
ready at onset + 1.12 s (per-band: up to onset + 1.275 s, the delta coupling window) instead of after the 2 s epoch
plus the reverse pass. Two caveats: the lab's own zero-phase EEGLAB filters are still in these epochs; and the epochs
are padded, not truly continuous. The padding was checked directly on the 840 raw-stream trials of gate 4 (same ARM
output, padded epoch vs running filter): median feature correlation 0.985 (lowest 0.867, C3 delta power, the
longest filter), same class 96.8% (`outputs/self_trigger/padding_check.json`).

**Gate 2: how precise must a trigger be?** Shipped model, onset moved by the trigger error:

| error (ms) | -200 | -100 | -50 | -25 | 0 | +25 | +50 | +100 | +200 |
|---|---|---|---|---|---|---|---|---|---|
| validation | 0.3710 | 0.4191 | 0.4298 | 0.4379 | 0.4384 | 0.4421 | 0.4466 | 0.4496 | 0.4584 |
| training | 0.3905 | 0.4333 | 0.4507 | 0.4535 | 0.4564 | 0.4594 | 0.4640 | 0.4646 | 0.4467 |

Asymmetric: early triggers hurt (-100 ms costs ~2 points, -200 ms ~6), late ones up to +100 ms do not. Safe band:
about -50 to +100 ms. (The validation rise at +200 ms is not on training subjects, so it is not read as a gain.)

**Gate 3: can the device find the stimulus from the EEG alone?** Raw recording -> ARM chain (bit-exact model) ->
causal 1-30 Hz at Cz -> matched filter against a 600 ms grand-average laser-evoked template from 80 training
subjects (3,082 trials). Detection = local maximum of the template gain with r >= 0.4, no 100 uV artifact, 1.5 s
refractory; available 600 ms after the onset it estimates. Threshold leave-one-subject-out for a target false-alarm
rate (false alarm = more than 1.5 s from every event marker in the file).

| false alarms / min | 0.5 | 1 | 2 | 5 |
|---|---|---|---|---|
| hits within +-50 ms (Cz) | 9.2% | 12.0% | 15.1% | 20.2% |
| hits within +-100 ms (Cz) | 10.8% | 14.2% | 18.0% | 24.9% |
| hits within +-50 ms (mean of Cz, C3, C4) | 1.4% | 3.0% | 7.6% | 15.2% |

Per-user template (the subject's own average over its first-half trials, detection scored on the second half; 14
subjects with enough trials, 372 trials, LOSO thresholds miss their false-alarm targets because each template has its
own scale): 4.3% at 1.1 FA/min, 5.4% at 1.8, 7.0% at 3.1, 11.0% at 6.1 (+-50 ms). Worse than the generic template.

Threshold-independent bound for this detector: its *strongest* detection within 1.5 s of a real stimulus is within
+-50 ms of it for only 27% of trials (35% within 100 ms; median offset +51 ms, 10-90% range -659 to +954 ms). A
generic single-channel matched filter cannot time single laser-evoked responses against ongoing EEG. Not tried: a
spatial filter over the full cap (the ARM already receives all 64 channels on the live path) or a learned detector;
those are the open route to self-triggering (a learned detector on the 16 features was tried later: see the next subsection). Many
detections fall within 1.5 s of some marker (unrated stimuli, prompts, other modalities in ds005293): they are not
counted as false alarms, which flatters the false-alarm rate if anything.

**Gate 4: end to end, no marker.** For trials the detector does find, the class from features at the detected
onset equals the class at the true onset for 97-98% of them (gate-1 causal model, D = 120). Accuracies on those
77-170 detected trials are too few to read. With the true onset, the continuous causal stream (raw recording, ARM
chain, running causal filters) scores 0.4653 with the causal model on all 840 trials (shipped model on the same
stream: 0.4694; lab epochs zero-phase on the same trials: 0.4373). That subset swings by 2-3 points between
variants (lab-epoch causal shipped gives 0.4573 there, but 0.3967 on the full set), so read it only as "no loss
from running the filters continuously on raw data".

**Conclusion.**
- Sample-by-sample (causal) processing is feasible: no measurable accuracy cost with delay-compensated windows,
  confirmed on raw continuous streams. This removes the epoch buffer and the reverse filter pass.
- A device that runs continuously but still needs the stimulus time is therefore feasible today if the stimulus
  comes with a marker (laser, contact-heat or any controlled stimulator outputs one), and tolerates a marker up to
  ~50 ms early or ~100 ms late.
- Finding the stimulus from the EEG alone does not work with the detectors tried (generic Cz template 12% of trials
  at 1 false alarm/min; three-channel and per-user templates worse). The features themselves are fine at the true
  onset; the detector is what fails. A learned detector on the 16 features (next subsection) does somewhat better, 18% at
  1 FA/min; full-cap spatial filtering is untested.
- A trigger-free index of ongoing (tonic) pain cannot be evaluated on these nine datasets, which are all brief
  laser stimuli; it needs tonic-pain recordings and non-evoked features (Path C), and remains future work.

### Sliding windows with a learned "stimulus here?" detector (measured 2026-11-27)

Question (user): run the 3 s pipeline on overlapping windows and add a "no pain / no stimulus" class, so the device
finds the stimulus itself. Test: the 16 device features computed every 50 ms on the continuous causal stream (same
23 recordings, 840 located trials, 15.2 h, 1.09 M windows as gate 3), and a gradient-boosting detector trained to
say "this window's onset mark is on a rated stimulus (within 25 ms)" vs "it is not" (misaligned windows within 1.5 s
of a stimulus, and quiet EEG). The detector is trained leave-one-subject-out; detection, thresholds (leave-one-
subject-out for a false-alarm rate) and scoring are gate 3's. Second variant: the 16 features plus the matched
filter's gain and correlation. Script `scripts/live/learned_trigger.py`; output
`outputs/learned_trigger/learned_trigger.json`.

| hits within +-50 ms at | 0.5 FA/min | 1 FA/min | 2 FA/min | 5 FA/min |
|---|---|---|---|---|
| gate 3 matched filter (Cz template) | 9.2% | 12.0% | 15.1% | 20.2% |
| **learned detector, 16 features** | **15.7%** | **18.4%** | **20.0%** | **21.3%** |
| learned detector, 16 features + matched filter | 15.4% | 17.1% | 19.2% | 22.0% |

- Window-level AUC (held-out person, median): 0.81 stimulus vs everything; **0.69 stimulus vs misaligned windows
  near the same stimulus**. The detector can tell "a stimulus happened around here" from quiet EEG fairly well, but
  not *when* to within the 50-100 ms the classifier needs.
- Threshold-free bound: its strongest window within 1.5 s of a stimulus is within +-50 ms for 26% of stimuli (37%
  within 100 ms), the same as the matched filter (27% / 35%). Timing is the limit, not the threshold.
- Grades at the detected onsets equal those at the true onsets for 95% of detections (causal model, 1 FA/min).
- End to end at 1 false alarm/min: of 840 stimuli, **82% missed, 9.3% detected with the right grade, 9.2%
  detected with a wrong grade**.

Reading: the "no-stimulus" class helps (+6 points at 1 FA/min over the template) but does not make
self-triggering work: more than 80% of stimuli are missed. The evoked response on three channels is too weak in
single trials to place in time. Untried: full-cap spatial filters (the live path receives all channels).

## Where accuracy can come from: more data, multi-event integration, calibration (measured 2026-11-21)

Asked by the user ("do these numbers mean anything; I want the highest accuracy in real time"). Locked split,
validation fixed (136 subjects, 5,722 trials), dataset-macro balanced, hardware path for linear heads. Scripts:
`scripts/analysis/trial_table.py` (reproduces 0.4384), `learning_curve.py`, `multi_event.py`. Outputs:
`outputs/learning_curve/learning_curve.json`, `outputs/multi_event/multi_event.json`.

**1. Would more data help?** Training subjects subsampled as whole subjects, stratified by dataset, 6 seeds:

| training subjects | 41 | 101 | 202 | 305 | 406 | points per doubling |
|---|---|---|---|---|---|---|
| linear head, 16 features (the device) | 0.4296 | 0.4362 | 0.4324 | 0.4374 | 0.4384 | **+0.2** (+-0.3) |
| gradient boosting, 16 features | 0.3968 | 0.4185 | 0.4216 | 0.4434 | 0.4441 | +1.4 (+-0.2) |
| gradient boosting, 194 rich features | 0.4024 | 0.4093 | 0.4117 | 0.4450 | 0.4543 | +1.3 (+-0.3) |

(Seed spread per point 0.4-1.4; the 16 columns were chosen on all training subjects, so the small-fraction
linear points are slightly optimistic.) Leave-one-dataset-out, training on k other datasets: linear 0.3846 / 0.4149
/ 0.4195 / 0.4322 and boosting 0.3658 / 0.3751 / 0.4063 / 0.4362 for k = 1 / 2 / 4 / 8.
The boosting rows look steep at the end (gbm194 +4.3 from 202 to 406 subjects). Part of that is tuning: `TUNED`
was chosen on all training subjects. With hyperparameters chosen by grouped CV inside each subsample
(`learning_curve.py regularised`, 4-setting grid, 3 seeds; `learning_curve_regularised.json`), gbm194 scores
0.4309 at 101 subjects and 0.4343 at 202 (CV picks depth 2, strong L2), vs 0.4543 at 406: +0.3 then +2.0 per doubling.
**Reading:** the device's linear head is saturated (+0.6 over the last doubling); more laser-rating recordings of the
same kind would not move it. Flexible models gained about 2 points over the last doubling, so more data might give
them 1-2 points per doubling (not extrapolated beyond one doubling). Dataset diversity helps somewhat more. More data
of this kind is not the route to a large jump.

**2. Deciding on the last N stimuli (causal windows, recording order; target = binned mean rating of the
window).** Shipped model, logits averaged:

| N | 1 | 2 | 3 | 5 | 10 | 20 |
|---|---|---|---|---|---|---|
| three-class | 0.4384 | 0.3987 | 0.3826 | 0.3756 | 0.3489 | 0.3510 |
| level-only control (subject's mean logit) | 0.3605 | 0.3563 | 0.3556 | 0.3562 | 0.3338 | 0.3510 |
| within-subject tracking r | 0.447 | 0.399 | 0.395 | 0.362 | 0.319 | 0.295 |
| shuffled-order control | 0.4384 | 0.4149 | 0.4098 | 0.4184 | 0.3872 | 0.4027 |
| severe (linear 16 -> 2 head) | 0.6175 | 0.5658 | 0.5519 | 0.5516 | 0.5267 | 0.6041 |

Averaging consecutive stimuli makes it **worse**. The controls say why: the model tracks trial-to-trial changes
within a person (r = 0.45 between centred predicted score and centred rating on single trials) but knows almost
nothing about a person's overall level (level-only predictor 0.36, near chance). Stimulus intensity varies from
trial to trial in these protocols, so averaging blurs exactly what the model sees, and pushes the target towards the
level it cannot estimate. (This refines "The diagnosis" above: the within-person deficit there is a level deficit.
The r = 0.45 tracking may largely reflect stimulus intensity, which varies trial to trial and drives both the
evoked response and the rating.) Shuffling trials within a subject scores higher than recording order at every
N >= 2 because ratings drift slowly through a session (|r| > 0.3 between rating and trial index in 39% of
validation subjects, either direction; lag-1 autocorrelation of ratings median +0.14) while the model's scores do
not (+0.02): ordered windows inherit a drift the EEG features do not follow. Periodic re-calibration may help.
Subject-bootstrap 95% intervals (resampled within dataset) and class counts per N are in the JSON.

**3. Fix the level: per-user bias calibration.** 3 numbers (2 for severe) fitted on each subject's first 20 trials
(class-balanced cross-entropy, weights untouched), scored on that subject's later trials; 111 of 136 validation
subjects have enough trials:

| | uncalibrated | bias-calibrated | 95% CI (subject bootstrap) |
|---|---|---|---|
| three-class, single trial | 0.4588 | **0.5257** | 0.478-0.585 |
| severe, single trial | 0.6455 | **0.6926** | 0.651-0.726 |

+6.7 and +4.7 points, now on the whole validation population (the earlier +7.9 / +4.5 came from 12 favourable
subjects). On the device this is 3 writable bias registers and a 20-stimulus calibration run, i.e. about 4-18 min of
rated stimuli at the measured inter-stimulus intervals (median 12.7-54 s by dataset, raw recordings).

Where the calibrated gain comes from: same 3,080 trials for every arm, paired subject bootstrap (resampled within
dataset, 400 reps), [mean, 95% CI] in points:

| arm | three-class | severe |
|---|---|---|
| calibration alone (no EEG: constant class from the first 20 ratings) | 0.3180 | 0.5404 |
| laser setting, uncalibrated / calibrated | 0.4223 / 0.4788 | 0.5725 / 0.6550 |
| **EEG (device head)**, uncalibrated / calibrated | 0.4589 / **0.5256** | 0.6457 / **0.6926** |
| **EEG + laser setting**, uncalibrated / calibrated | 0.4849 / **0.5485** | 0.6326 / **0.7012** |
| calibration gain, EEG (paired) | +7.2 [+2.3, +13.5] | +4.3 [-0.2, +8.5] |
| EEG vs laser, both calibrated (paired) | +5.0 [-1.5, +13.2] | +3.5 [-1.7, +8.5] |
| EEG + laser vs laser, both calibrated (paired) | **+7.2 [+1.4, +15.0]** | +4.2 [-1.0, +8.5] |
| EEG vs laser, uncalibrated (paired) | +3.3 [-1.4, +8.0] | **+6.9 [+2.4, +11.8]** |

Calibration does not work through the rating prior alone (0.318). Under calibration the EEG beats the stimulator
setting by 3.5-5 points, not significant on its own, but adding the EEG to the setting is significant for three
classes. The best measured device configuration is EEG + stimulator setting + bias calibration: 0.5485 three-class,
0.7012 severe. Noise note: the project's +-0.7 applies to paired comparisons on the full validation set; an absolute
number on a subject subset carries +-3 to +-6 points of subject-sampling uncertainty (intervals above).

**4. Repeated identical stimulus (uses stimulus-condition knowledge: the device would repeat one fixed probe).**
Windows of N consecutive trials with the same event code: tracking r rises 0.27 -> 0.33 -> 0.48 (N = 1, 5, 10) but
uncalibrated accuracy stays flat (0.4386 -> 0.4335 at N = 5). With calibration as well: three-class 0.5254 -> 0.5319
(N = 5, flat); severe 0.6923 -> 0.7371 (N = 5, CI 0.644-0.820, 7 datasets). Beyond N = 5 too few datasets have
enough repeats to score.

**Conclusion for a real-time device.**
- The largest lever measured is **per-user calibration** (+4 to +7 points from 3 numbers and 20 stimuli, 4-18 min).
  Best measured configuration: EEG + stimulator setting + calibration, single stimulus: 0.70 severe-or-not, 0.55
  three-class, result 1.1-2 s after each stimulus. The stimulator setting is known to a stimulus-locked device.
- Averaging over recent stimuli hurts when stimuli vary; it only helps for a repeated fixed probe, and then modestly.
- More recordings of the same kind help flexible models by ~1.3 points per doubling and the device head not at all.
- What could change the ceiling is different information: a person's level (calibration, done), richer spatial data
  (full cap, untested beyond the 14-electrode check), other stimulus types or ongoing-pain recordings (untested here).

## Can EEG track ongoing pain continuously? ds008349 (measured 2026-11-21)

New data (survey: `docs/data_survey.md`): OpenNeuro ds008349 (CC0, Universite Laval), 124 adults with a
thermal-active run: the thermode is held for 500 s at three per-person levels (stim codes 50/100/150, e.g.
41.6/44.3/46.3 deg C) in 9 blocks of 44-64 s, while the subject rates pain continuously on a slider; `rating`,
`stim` and `thermode` are recorded with the 63-channel EEG at 1 kHz. A thermal-passive run repeats the heat
without rating. Not added to `dataset_registry` (separate study). Scripts: `scripts/continuous/`; outputs:
`outputs/continuous_pain/` (split, results, logs).

**Design, fixed before results.** Exclusion: rating placeholder/missing (1 subject); 92 dev / 31 held-out subjects
(seed 20261121, `split.json`); lag (2 s) and ridge penalty chosen on dev CV only; held-out scored once. Fully causal,
as a device would run: 1 Hz high-pass, 60 Hz notch, average reference, log band power (delta-gamma) in 2 s windows
every 1 s, expanding (past-only) per-subject normalisation, ridge regression to the rating 2 s later. **The block
order is the same for every subject**, so time-in-run predicts the level and slow EEG drift could fake tracking;
hence the tests below: a circular-shift null per subject and sign agreement at the 8 level steps (up and down),
both compared with a time-only model (a clock), which also passes them partly (29%, 0.62).

**Held-out (31 new people, no calibration), medians per subject:**

| model | r over time | beyond circular null | block rho | step sign agreement | between-person r |
|---|---|---|---|---|---|
| EEG, full cap | 0.21 | **61%** | 0.68 | **0.71** | -0.07 |
| EEG, Cz/C3/C4 | 0.16 | 52% | 0.48 | 0.69 | -0.26 |
| time in run only (cubic) | 0.28 | 29% | 0.43 | 0.62 | - |
| thermode temperature only | 0.72 | 100% | 0.86 | 0.90 | -0.30 |
| EEG + temperature | 0.59 | 97% | 0.82 | 0.88 | -0.34 |

Dev CV agrees (full cap: r 0.17, 50% beyond null, steps 0.645; time-only 26% / 0.61). Ablations on dev: without
motor/hand channels r 0.157, without gamma 0.14, without temporal channels 0.147, vs 0.172: no single artefact
source carries it.

**Passive transfer** (model trained on active runs, applied to the same held-out people's passive runs; scored
against the thermode trace, since passive runs have no rating):

| | active vs thermode | passive vs thermode |
|---|---|---|
| full cap: r / beyond null / block rho / steps | 0.16 / 55% / 0.70 / 0.72 | 0.09 / 26% / 0.47 / 0.63 |
| Cz/C3/C4 | 0.11 / 35% / 0.57 / 0.70 | 0.13 / 32% / 0.47 / 0.72 |

**Controls** (`controls.json`; held-out subjects re-scored for controls only, nothing selected on them):
- *EEG vs a clock, paired per subject* (rating target). Full cap vs time-only: circular-null pass 64% vs 26%
  (Wilcoxon p = 0.003 held-out, 0.002 dev CV), step agreement 0.71 vs 0.62 (p = 0.047 held-out, 0.04 dev). Cz/C3/C4:
  steps p = 0.03 held-out, null pass p = 0.11 held-out / 0.03 dev. Note that on raw r a clock scores higher (0.28 vs
  0.21) because of the fixed order. After removing a per-subject cubic time trend from prediction and rating, the
  full-cap tracking remains: median r 0.18, 58% beyond the circular null (Cz/C3/C4: 0.17, 55%).
- *Does EEG add to temperature?* EEG trained (dev) on the residual of the temperature model predicts held-out
  residuals: median r 0.20, 55% beyond null (Cz/C3/C4 0.14, 52%). The joint ridge fit in the table (0.59) was a poor
  fit, not evidence against the EEG. Part of that residual may still be rating behaviour rather than pain.
- *Passive runs with references* (scored against the thermode trace). Here the circular null is not drift-proof: a
  clock passes it in 81-87% of subjects, so use steps and block rho (clock 0.545 / 0.32):

  | model | active: steps / block rho | passive: steps / block rho |
  |---|---|---|
  | EEG full cap | 0.72 / 0.70 | 0.63 / 0.47 |
  | EEG Cz/C3/C4 | 0.70 / 0.57 | 0.72 / 0.47 |
  | EEG without frontal (Fp/AF) | 0.72 / 0.62 | 0.62 / 0.38 |
  | time only | 0.55 / 0.32 | 0.55 / 0.32 |
  | temperature only | 1.00 / 0.95 | 1.00 / 0.95 |

  In passive runs (no slider, no rating) the EEG still follows the heat better than a clock, more weakly than in
  active runs for the full cap; Cz/C3/C4 holds its step agreement. Removing frontal channels does not remove the
  task-related part, so eye movements are not the explanation.

**Reading.**
- EEG alone follows ongoing pain within a person, in new people, causally, and beats a clock in paired tests:
  detectable but weak (median r about 0.2; right direction at about 70% of level changes).
- It carries rating information beyond the stimulus temperature.
- Part of the full-cap signal depends on doing the rating task (it weakens in passive runs); the Cz/C3/C4 signal
  appears in passive runs too.
- Like the laser data, the EEG does not tell who is in more pain (between-person r near zero or negative), so an
  absolute pain level needs per-user calibration.
- The stimulus temperature explains the rating far better (r 0.72); a clinical device does not have it.
- 31 held-out subjects: intervals are wide; read the pattern, not the second decimal.

### Fake triggers on ongoing pain (measured 2026-11-27)

Question (user): feed the core consecutive 1,500-sample blocks with a fake stimulus at sample 500 of each, so it
classifies continuously; would the output be right? Test: the shipped model, untouched (hardware path), on all 123
ds008349 thermal-active subjects (sustained heat, continuous rating), input made to resemble training (average
reference, 1-100 Hz, 60 Hz notch, Cz/C3/C4), a 1 s / 2 s epoch at every fake trigger: 35,178 windows
(`scripts/continuous/fake_trigger_test.py`, `outputs/continuous_pain/fake_trigger_test.json`).

| measure | result | reference |
|---|---|---|
| Spearman r, model score (High - Low logit) vs rating, median per subject | 0.017 | 0 |
| subjects beyond a circular-shift null | 18% | a clock alone passes 26-29% here |
| balanced accuracy vs heat level (Low/Mod/High <-> 50/100/150) | 0.339 | chance 0.333 |
| balanced accuracy vs the subject's rating terciles | 0.279 | chance 0.333 |
| classes output (Low / Moderate / High) | 82% / 4% / 14% | |

No relation to ongoing pain: the model reads the response to a stimulus, and a fake trigger has none. Periodic
fake triggers are fine to show the pipeline running continuously (and the board would ignore every second one,
since a trigger during the previous 2 s capture is dropped), but the class is not a pain reading. A continuous
output needs a continuous model (see above: causal band power, within-person r ~0.2).

## Implications for the RTL

`RTL/feature_vector_generator.v` line 15 hardcodes `{alpha, beta, theta}`. The
measurements above show that vector is the weakest of the options tested. A revision
should carry, in priority order:

1. **Time-domain evoked-potential values** — N2 amplitude, P2 amplitude, N2–P2
   peak-to-peak, per channel. Highest value per column of anything measured.
2. **Delta (1–4 Hz) and gamma (30–45 Hz)** band power. Gamma stops at 45 Hz so
   50/60 Hz mains interference can never enter.
3. **Absolute power alongside the baseline ratio.** The ratio discards overall
   magnitude, and subject-level magnitude carries real signal.

Note that evoked-potential features are **signed** — an N2 amplitude is negative by
definition — so the existing unsigned power quantizer cannot represent them. See
`fit_uint8_bounds` / `apply_uint8_bounds` in `rich_feature_extraction.py`.

Four electrodes are sufficient. A 14-electrode montage produced no gain and began
overfitting (training/validation gap widened from 0.001 to 0.038).

### The specification, now that the feature list is frozen

`hardcoded_16.py` writes `outputs/pivots/hardcoded_features.json`, which carries every
column's channel, band, time window, signedness and fitted 8-bit bounds. The short
version, for the severe-pain configuration that is the one worth building:

| | requirement |
|---|---|
| electrodes | **Cz, C3, C4. Fz is not used by any selected column.** |
| bands | **delta 1-4 Hz and theta 4-8 Hz only.** Of the three bands currently wired in, only theta survives; alpha and beta appear nowhere. |
| evoked potential | N2-P2 peak-to-peak, P2 peak, and RMS over 0.00-0.60 s, all at Cz |
| windows | 0.00-0.30, 0.00-0.60, 0.15-0.55, 0.30-0.55 s |
| coupling | one pair, one band: C3-C4 delta correlation |
| autoregressive solver | **not needed.** Dropping the two MVAR columns from the three-class list and reselecting costs +0.26 points, and the severe list never selected one. |
| input path | **signed**, 7 of 8 columns. 8-bit quantization costs +0.37 points on severe and -0.22 on three-class -- both inside noise. |
| per-user storage | 51 numbers for a personalized 16->3 head, or **3 numbers** for offsets alone, which captures most of the gain |

Sixteen columns also beat the whole 599-column pool by 1.8 points, so the compact
extractor is not a compromise made for area -- it is the more accurate option.

## Reproducing

Feature archives and checkpoints are gitignored — several exceed GitHub's 100 MB
limit and all regenerate from source. Raw recordings are expected in `data_cache/`.

```bash
# Continuous-device gates (needs data_cache/ and data_cache/continuous/). self_trigger.py score
# reads the gitignored outputs/causal_filter/features.npz, so run causal_filter.py extract first.
.venv/bin/python scripts/hardware/causal_filter.py extract && .venv/bin/python scripts/hardware/causal_filter.py score
.venv/bin/python scripts/live/self_trigger.py run && .venv/bin/python scripts/live/self_trigger.py score
SELF_TRIGGER_CH=peruser .venv/bin/python scripts/live/self_trigger.py run   # also mean3; then score likewise

# Rich features: 28,452 trials x 194 features, roughly 6 minutes
python scripts/preprocessing/build_rich_pilot.py \
    --datasets ds005284 ds005285 ds005286 ds005289 ds005291 \
               ds005292 ds005293 ds005280 ds005473 \
    --out outputs/rich_full/rich_all9_features.npz

# Train the classifier on them
python scripts/preprocessing/train_lstm.py \
    --feature-mode rich \
    --rich-features outputs/rich_full/rich_all9_features.npz \
    --class-balance-strength 0.5 \
    --split-from-checkpoint outputs/all9_full/all9_pain_lstm_final_seed20260726.pt

# Train the score model instead
python scripts/preprocessing/train_lstm_score.py \
    --rich-features outputs/rich_full/rich_all9_features.npz
```

The three pivots read the PAC and MVAR archives and the locked split, and take their
defaults from `winning_config.py`, so they need no arguments:

```bash
python scripts/preprocessing/severe_detection.py    # 15-30 min
python scripts/preprocessing/personalized_head.py   # 10-25 min
python scripts/preprocessing/hardcoded_16.py        # 5-10 min, reads the first one's JSON
```

Each writes its numbers to `outputs/pivots/`.

## Scripts

**The standing configuration and the pivots built on it**
- `winning_config.py` — the 599-column pool, the tuned settings, the locked split and
  the selected 16 columns, in one place so no experiment silently re-baselines
- `severe_detection.py` — pivot 1, the binary reframings of the task
- `personalized_head.py` — pivot 2, a per-user head over the frozen features
- `hardcoded_16.py` — pivot 3, the fixed extractor and its hardware manifest
- `all_families_selection.py` — every feature family competing for the same slots
- `cascade_and_labels_check.py` — two-stage classification and per-subject labels

**Feature pipeline**
- `rich_feature_extraction.py` — the feature computation
- `build_rich_pilot.py` — builds archives from raw EEG
- `build_raw_epochs.py` — saves raw waveforms for CNN experiments

**Models**
- `train_lstm.py` — classifier, `--feature-mode rich`
- `train_lstm_score.py` — 0–10 score prediction
- `train_hybrid.py` — CNN + LSTM, **untested at time of writing**

**Diagnostics that drove the decisions**
- `feature_ceiling_check.py` — showed features, not the model, were the limit
- `erp_validation.py` — verified the evoked potential and its time windows
- `compare_feature_sets.py` — measured old versus new feature sets
- `task_ceiling_check.py` — what each version of the task can support

**Negative results, kept so they are not repeated**
- `normalization_probe.py` — per-subject normalization hurts
- `within_subject_probe.py` — the model largely rides subject base rates
- `single_vs_pooled_check.py` — pooling beats single-dataset training
- `mvar_features.py` — directed connectivity adds nothing here
- `regression_then_bin_check.py`, `score_to_class_check.py` — score-to-class mappings
