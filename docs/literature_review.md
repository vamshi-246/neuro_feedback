# Literature review: EEG pain decoding and EEG classifiers in hardware

Draft 1, 2026-11-16. Phase 3 of [PLAN.md](../PLAN.md). BibTeX entries are in
[references.bib](references.bib).

**How each number was checked.** Every row carries a *verification level*:

- **FT**: read from the full text (local PDF in `papers/`).
- **AB**: read from the published abstract via the Europe PMC record.
- **SEC**: taken from a review or secondary source, not yet checked against the
  original.

Upgrade SEC → AB/FT before a number goes into the final report. Nothing here is from
memory.

---

## 1. Where this project sits, in one paragraph

Software studies report EEG pain-classification accuracies of 62–100%. Nearly all of them
are binary or few-class, small (10–50 subjects), and evaluated with within-dataset
cross-validation. When the same kind of model is tested on **new people or new
sessions**, accuracy collapses toward chance: 73% → 60–68% binary (Mari 2023), and
regression no better than a dummy baseline (Mari 2026). Hardware work on EEG exists for
seizure, anaesthesia depth, emotion and neurofeedback filtering, but **we found no
FPGA/ASIC implementation of EEG-based pain-intensity classification**. Commercial
EEG-derived nociception indices (qNOX) discriminate noxious stimuli poorly in independent
validation (AUC 0.52–0.67).

This project contributes on both sides:
- a three-class, cross-subject classifier evaluated on 678 people from the largest public
  laser-evoked EEG dataset;
- the first (to our knowledge) bit-exact FPGA implementation of such a classifier.

## 2. The dataset this project uses

| Ref | What | Verif. |
|---|---|---|
| Zhao et al. 2025, *Sci Data* 12:1536 | "A comprehensive EEG dataset of laser-evoked potentials for pain research." **678 healthy participants**, high-density EEG, single-trial pain ratings, laser 2.5–4.5 J on the left/right hand dorsum, no intervention. Described as the largest nociceptive-evoked EEG dataset to date. **Reports no classification accuracy**, so there is no published baseline on this data to beat or match | AB |

Implication: our 678-subject / 9-sub-dataset split covers the whole published cohort. Any
accuracy reported here is, as far as we found, the first decoding benchmark on it.
(Check this claim once more against citing papers before the final report.)

## 3. Software EEG pain decoding

Protocol columns matter more than the accuracy column. "Within" means train and test
trials come from the same people. "Cross" means test subjects were never seen in training.

### 3a. Primary studies

| Study | Stimulus | N | Classes | Protocol | Result | Verif. |
|---|---|---|---|---|---|---|
| Huang et al. 2013, *NeuroImage* 81:283 | Laser (LEP) | n/r in abstract | 2 (low/high) + continuous 0–10 | Within **and** cross-individual | **86.3% within, 80.3% cross** (binary, Naïve Bayes on single-trial LEP features) | AB |
| Schulz et al. 2012, *Cereb Cortex* 22:1118 | Repeated identical painful stimuli | n/r in abstract | 2 (pain sensitivity) | Cross (trained on a group, predicting another individual) | **83%**; driven by ~8 Hz and ~80 Hz gamma responses | AB |
| Vijayakumar et al. 2017, *IEEE TBME* 64:2988 | Tonic thermal | n/r in abstract | up to 10 | Independent test subject | **89.45%** mean | AB |
| Misra et al. 2017, *J Neurophysiol* 117:786 | 4 s low/high pain stimulus | n/r in abstract | 2 | Leave-one-out CV | **89.58%** | AB |
| Mari et al. 2023, *Sci Rep* 13:242 | Painful stimulation (healthy) | 25 + 15 | 2 (high/low) | CV, then **external validation** on new people | **73.18% CV → 68.32% external → 60.42%** with new stimulation parameters | AB |
| Mari et al. 2026, *J Pain* (106416) | Pneumatic pressure, 10 levels | 40 dev + 51 cross + 25 within | continuous + 2 | Internal, cross-subject external, temporal external | Binary **64% internal → 58% external**. Regression **did not beat a dummy mean predictor** | AB |
| Han et al. 2021, *Neural Plast* (5543974) | Resting EEG before surgery → postoperative pain | n/r in abstract | 2 | n/r | 92.54%, r = 0.84 | AB |

Huang 2013 and Schulz 2012 are the closest prior work to ours (laser/evoked, cross-subject),
and both are binary. Neither is three-class on hundreds of subjects.

### 3b. Reviews (use for the "landscape" paragraph, not for head-to-head rows)

| Review | Key finding | Verif. |
|---|---|---|
| Mari et al. 2022, *J Pain* 23:349 (systematic review, 44 studies) | Best-model accuracies **62–100%** for intensity (22 studies), 57–99% phenotype, 65–95.24% treatment response. No meta-analysis possible (heterogeneous methods); external validation needed | AB |
| Alshehri et al. 2025, *Diagnostics* 15:300 | 19 ML/DL studies tabulated, 72.7–99%, mostly cold-pressor, 10–44 subjects (one with 366). The review reports **no validation scheme** for any of them | SEC (the review itself is AB) |
| van der Miesen et al. 2019, *Pain Rep* 4:e751 (47 neuroimaging studies) | Only **~9%** of ML neuroimaging pain papers tested on an independent cohort. "The field is in the early stages of biomarker development" | AB |
| Pinheiro et al. 2016, *PLoS ONE* 11:e0149085 (chronic pain qEEG) | Chronic pain is associated with increased resting theta and alpha power | FT (`papers/pone.0149085.pdf`) |

### 3c. Commercial EEG nociception index (the closest "product")

| Ref | Finding | Verif. |
|---|---|---|
| Kong et al. 2025, *Br J Anaesth* (qNOX validation, 83 patients) | AUC for noxious vs. non-noxious: **0.52–0.67**. The authors conclude qNOX "had a poor ability to discriminate noxious stimuli" | AB |

### 3d. What this means for presenting 0.4384

- Chance is 0.3333 for three classes. Ours is **+10.5 points above chance**, balanced,
  three-class, on **136 unseen subjects** (5,722 trials).
- The binary equivalents from this project (severe-vs-not, low-vs-high; see `RESULTS.md`)
  are the fair comparison to the binary literature rows.
- The external-validation studies (Mari 2023, 2026) and qNOX (Kong 2025) show that the
  80–99% figures don't survive new subjects. **Our protocol is the external-validation
  kind.** Put this argument in the report and the viva.

## 4. EEG and biosignal classifiers in hardware

| Work | Task | Platform | Resources / power / latency | Accuracy (protocol) | Verif. |
|---|---|---|---|---|---|
| Rizal et al. 2022, *Electronics* 11:3026 | Epilepsy (normal / inter-ictal / ictal), Hjorth + KNN | Zynq **XC7Z030** (PS UART → PL via GPIO), 100 MHz, 32-bit fixed point | LUT < 10%; result in **0.015 s** | 90.74%, Bonn dataset (3 classes) | FT |
| Chen et al. 2018, ISLPED (CLINK) | Neurofeedback band filtering by compact LSTM | Zynq-7030 (128 ch), Virtex VU9P, 15 nm ASIC | **0.8 W** on Zynq-7030; 84% fewer operations than conventional filtering; 272.8 pJ/inference (ASIC) | n/a (filter approximation) | FT |
| Cao et al. (FPGA ECG, Inception-ResNeXt + CWT) | ECG arrhythmia, 5-class MIT-BIH | Artix-7 XC7A35T (from their comparison table) | **200 mW dynamic**, 0.0767 mJ/inference, 0 BRAM | 99.5% | FT (abstract and table; the table layout is garbled in extraction, so re-check resource numbers) |
| Verma et al. 2010, *IEEE JSSC* 45:804 | Seizure-detection front end + feature extraction SoC | 1 V CMOS SoC (1 channel) | **9 µJ per feature vector** at 0.5 Hz; LNA 3.5 µW; 14× system power reduction | classifier off-chip | SEC (search abstract; fetch MIT DSpace PDF) |
| Chowdhury et al. 2022, *IEEE TBME* 69:314 | Depth of anaesthesia (mouse EEG), 2 features + logistic regression | FPGA | n/r in abstract | 94% per 1 s epoch, 16 mice | AB |
| Gonzalez et al. 2020, *IEEE Access* 8:140896 (BioCNN) | EEG emotion | Spartan-6 (Digilent Atlys) | Conference version: 11 GOps/W, < 1 ms latency | "competitive", subject-specific | SEC |
| IEEE Access 2018 (STFT + SVM seizure, HLS) | Seizure | Zynq **XC7Z020**, 100 MHz | 380 mW PL, 313 µs per classification | n/r | SEC (authors not yet identified) |
| Wang et al. 2024, *Sensors* 25:33 | Closed-loop seizure detection and stimulation | 55 nm ASIC, FPGA-verified | detection every 64 ms | > 90% | AB |
| **This work** | Pain intensity, 3 classes, cross-subject | **Zynq XC7Z010** | *Fill from Phase 1 reports*: LUT/FF/BRAM/DSP, Fmax, power. Latency 2.31 M cycles ≈ 46 ms @ 50 MHz after 2 s of data | **0.4384** balanced, 136 unseen subjects; RTL = golden bit-exact | — |

Notes for the comparison:
- Almost every hardware paper evaluates on a small, within-dataset split (Bonn, MIT-BIH,
  DEAP). None of them validates **bit-exactness** between the software model and the RTL.
  Most report "accuracy on FPGA" from a handful of vectors.
- Put power in context: our design is latency-tolerant (one decision per stimulus), so the
  meaningful number is **energy per decision** (power × 46 ms), next to Cao's mJ/inference
  and Verma's µJ/feature vector.
- Neurofeedback-specific hardware (CLINK) does filtering for closed-loop stimulation, not
  classification of a perceptual state.

## 5. Gap statement (draft for the report)

> EEG-based pain decoding reports high accuracy in small within-dataset studies, but
> independent validation shows these figures do not transfer to new individuals.
> Meanwhile, EEG processors on FPGA/ASIC target seizure, anaesthesia depth and emotion.
> We found no hardware implementation of pain-intensity classification. We present a
> three-class pain-intensity classifier validated on 136 previously unseen subjects from
> the largest public laser-evoked EEG dataset (678 participants). It is implemented as
> bit-exact, divide/log-free RTL on a Zynq-7010, with equivalence verified from float
> software through integer golden model and RTL to silicon.

## 6. Still to do in Phase 3

- [ ] Upgrade SEC rows: Verma 2010 (MIT DSpace PDF), BioCNN journal numbers, identify the
      IEEE Access 2018 XC7Z020 seizure paper, and Alshehri's 19 studies (pick 3–4
      representative primaries: Nezam 2018, Afrasiabi 2021, Yu 2020).
- [ ] Get N subjects for Huang 2013, Schulz 2012, Vijayakumar 2017 and Misra 2017 from
      the full text.
- [ ] Search papers citing Zhao 2025 (*Sci Data*) for any decoding benchmark on the same
      dataset.
- [ ] Add 1–2 EEG neurofeedback system papers (`papers/vamshi/Recent 2.pdf`: Wang 2021
      attention neurofeedback; Marzbani 2016 review) for the Path C / future-work section.
- [ ] Fill the "This work" row after Phase 1.

Network note: openneuro.org, core.ac.uk and frontiersin.org failed to resolve from this
machine on 2026-11-16. Europe PMC
(`https://www.ebi.ac.uk/europepmc/webservices/rest/search?...&resultType=core`) worked
and is the most reliable way to verify abstracts.
