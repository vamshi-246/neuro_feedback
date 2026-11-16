# Literature review: EEG pain decoding and EEG classifiers in hardware

Draft 2, 2026-11-16. Phase 3 of [PLAN.md](../PLAN.md). BibTeX entries are in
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

| Zhuang et al. 2026, *NeuroImage* 341:122251 (same lab, Hu L) | Normative values and a pain-rating model from LEPs, **N = 936**. A linear mixed-effects model predicts subjective ratings from LEP features. **N1, N2 and P2 amplitudes, N2 latency and γ-band ERS** mediate the link between stimulus intensity and perceived pain. The abstract reports **no accuracy, R² or held-out-subject validation** | AB |

Implications:
- Our 678-subject / 9-sub-dataset split covers the whole Zhao 2025 cohort. Citing papers
  were checked on 2026-11-16 (Semantic Scholar: 2 citing papers). Neither reports
  **classification on held-out subjects**. So the claim is: *the first held-out-subject
  classification benchmark on this dataset that we found*. Don't claim "first model": Zhuang
  2026 already models ratings, in-sample.
- Zhuang 2026 independently identifies **N2, P2 and gamma** as the key pain-encoding LEP
  features. Our feature selection, made on training rows only, picked N2/P2 amplitudes as
  its strongest columns. That is independent support for the hardware feature set.

## 3. Software EEG pain decoding

Protocol columns matter more than the accuracy column. "Within" means train and test
trials come from the same people. "Cross" means test subjects were never seen in training.

### 3a. Primary studies

| Study | Stimulus | N | Classes | Protocol | Result | Verif. |
|---|---|---|---|---|---|---|
| Huang et al. 2013, *NeuroImage* 81:283 | Laser (LEP) | n/r in abstract | 2 (low/high) + continuous 0–10 | Within **and** cross-individual | **86.3% within, 80.3% cross** (binary, Naïve Bayes on single-trial LEP features; SD ≈ 8.4–8.5%) | AB |
| Schulz et al. 2012, *Cereb Cortex* 22:1118 | Repeated identical painful (laser) stimuli | 23 (SEC: secondary listing; 60 laser stimuli each) | 2 (pain sensitivity) | Cross (trained on a group, predicting another individual) | **83%**; driven by ~8 Hz and ~80 Hz gamma responses | AB |
| Vijayakumar et al. 2017, *IEEE TBME* 64:2988 | Tonic thermal | n/r in abstract | up to 10 (pain score 1–10) | "Independent test subject" (wavelet features of EEG independent components) | **89.45%** mean; gamma band most important | AB |
| Misra et al. 2017, *J Neurophysiol* 117:786 | 4 s low/high pain stimulus, high-density EEG | n/r in abstract | 2 | Leave-one-out CV (unit left out not stated in abstract) | **89.58%**; features: medial-prefrontal theta and gamma, contralateral sensorimotor low beta | AB |
| Mari et al. 2023, *Sci Rep* 13:242 | Painful stimulation (healthy) | 25 + 15 | 2 (high/low) | CV, then **external validation** on new people | **73.18% CV → 68.32% external → 60.42%** with new stimulation parameters | AB |
| Mari et al. 2026, *J Pain* (106416) | Pneumatic pressure, 10 levels | 40 dev + 51 cross + 25 within | continuous + 2 | Internal, cross-subject external, temporal external | Binary **64% internal → 58% external**. Regression **did not beat a dummy mean predictor** | AB |
| Afrasiabi et al. 2020, *Physiol Meas* 41(11) | Cold pressor | 32 | 5 | n/r in abstract | 85.6% (EEG synchronization features, dynamic ensemble selection) | AB |
| Alenizi, Nezam et al. 2026, *Cogn Neurodyn* 20:141 | Cold pressor (until intolerable) | 44 | 5 | n/r in abstract | 88.5% (band-wise GNN) | AB |
| Han et al. 2021, *Neural Plast* (5543974) | Resting EEG before surgery → postoperative pain | n/r in abstract | 2 | n/r | 92.54%, r = 0.84 | AB |

Huang 2013 and Schulz 2012 are the closest prior work to ours (laser/evoked, cross-subject),
and both are binary. Neither is three-class on hundreds of subjects. The cold-pressor
studies (Afrasiabi, Alenizi/Nezam) report 5-class accuracy above 85% on 32–44 subjects. Their
abstracts don't state whether test subjects were held out. Many such studies split
**time segments of the same recordings**, which is not comparable to our protocol. Say so
explicitly, rather than implying they are wrong.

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
| Verma et al. 2010, *IEEE JSSC* 45:804 | Seizure-detection front end + feature extraction SoC | 1 V SoC, 1 channel per chip (up to 18 worn) | **9 µJ per feature vector** at 0.5 Hz; local processing lowers system power **14×** | classifier off-chip | AB |
| Chowdhury et al. 2022, *IEEE TBME* 69:314 | Depth of anaesthesia (mouse EEG), 2 features + logistic regression | FPGA | n/r in abstract | 94% per 1 s epoch, 16 mice | AB |
| Gonzalez et al. 2020, *IEEE Access* 8:140896 (BioCNN) | EEG emotion (Emotiv Epoc+; DEAP, DREAMER, 5 in-house) | Spartan-6 (Digilent Atlys) | **11 GOps/W, 1.65 GOps, < 1 ms** | "competitive" (no % in abstract), subject-specific training | AB |
| Wang, Shi, Choy 2018, *IEEE Access* (STFT + SVM, HLS) | Seizure, CHB-MIT, patient-specific | Zynq **XC7Z020**, 100 MHz | **380 mW** PL; **313 µs** per classification | sensitivity 98.4%, 0.356 false detections/h, 6 s mean latency | AB |
| Wang et al. 2024, *Sensors* 25:33 | Closed-loop seizure detection and stimulation | 55 nm ASIC, FPGA-verified | detection every 64 ms | > 90% | AB |
| **This work** | Pain intensity, 3 classes, cross-subject | **Zynq XC7Z010** | 5,323 LUT / 5,031 FF / 22.5 BRAM36 / 10 DSP48 (routed, 50 MHz met, WNS +7.3 ns, est. Fmax ≈ 78 MHz, 0.148 W vectorless; `reports/SUMMARY.md`). Latency 2.31 M cycles ≈ 46 ms @ 50 MHz after 2 s of data | **0.4384** balanced, 136 unseen subjects; RTL = golden bit-exact | — |

Notes for the comparison:
- Almost every hardware paper evaluates on a small, within-dataset split (Bonn, MIT-BIH,
  DEAP). None of them validates **bit-exactness** between the software model and the RTL.
  Most report "accuracy on FPGA" from a handful of vectors.
- Put power in context: our design is latency-tolerant (one decision per stimulus), so the
  meaningful number is **energy per decision** (power × 46 ms), next to Cao's mJ/inference
  and Verma's µJ/feature vector.
- Neurofeedback-specific hardware (CLINK) does filtering for closed-loop stimulation, not
  classification of a perceptual state.

## 5. Neurofeedback context (for the Path C / future-work chapter)

| Ref | Relevance | Verif. |
|---|---|---|
| Marzbani et al. 2016, *Basic Clin Neurosci* 7(2):143–158 | System-design review of neurofeedback: amplifier → processing → feedback loop, protocols by band. Lists **pain management** among clinical applications | FT |
| Wang et al. 2021, *J Healthc Eng* 5535810 | Closed-loop EEG neurofeedback (attention): improved random forest, 5 attention levels, **79.34%** offline, online study with 10 young adults, significant training effect (p < 0.05). A template for the online evaluation a Path C pain-neurofeedback system would need | FT |
| Chen et al. 2018 (CLINK) | Neurofeedback-specific hardware: the closed loop needs low-latency band extraction. Supports the causal-filter redesign proposed for Path C | FT |
| Pinheiro et al. 2016 | Resting theta/alpha increases in chronic pain: candidate features for a trigger-free (Path C) index | FT |

## 6. Gap statement (draft for the report)

> EEG-based pain decoding reports high accuracy in small within-dataset studies, but
> independent validation shows these figures do not transfer to new individuals.
> Meanwhile, EEG processors on FPGA/ASIC target seizure, anaesthesia depth and emotion.
> We found no hardware implementation of pain-intensity classification. The largest public
> laser-evoked EEG dataset (678 participants) has, to our knowledge, no published
> held-out-subject classification benchmark. We present a three-class pain-intensity
> classifier validated on 136 previously unseen subjects from it. It is implemented as
> bit-exact, divide/log-free RTL on a Zynq-7010, with equivalence verified from float
> software through integer golden model and RTL to silicon.

## 7. Remaining gaps (need full text: institutional access or the library)

Phase 3 is complete enough for the report. These items could not be fetched from this
machine (several publisher hosts fail DNS here). Fill them from the PDFs if available:

- [ ] Subject counts for Huang 2013, Vijayakumar 2017 and Misra 2017. Confirm Schulz 2012
      N = 23 from the original.
- [ ] Validation unit for Misra 2017 (leave-one-trial vs leave-one-subject) and the cold-pressor
      studies, so that the "protocol" column is exact.
- [ ] Zhuang 2026 full text: does it report any held-out prediction score? If yes, add it to
      the comparison table as the closest same-data result.
- [ ] Cao et al. ECG: venue/year and a clean read of their resource table.
- [x] Fill the "This work" row after Phase 1.

Network note: on 2026-11-16, Europe PMC REST
(`https://www.ebi.ac.uk/europepmc/webservices/rest/search?...&resultType=core`) and the
Semantic Scholar Graph API (`https://api.semanticscholar.org/graph/v1/paper/DOI:<doi>`)
worked from this machine. ncbi.nlm.nih.gov, openneuro.org, doaj.org, dspace.mit.edu and
frontiersin.org did not resolve.
