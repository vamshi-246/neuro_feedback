# Pain EEG data beyond the nine laser datasets: survey (2026-11-21)

**Why.** The measurements in `RESULTS.md` ("Where accuracy can come from") show that more recordings of the same kind
(brief laser pulses, one rating per pulse) will not move the device model, and that a monitor of ongoing pain cannot
be tested on the nine datasets. This survey asks which public data could change that, for the device goal: EEG
streams in, pain is detected in real time.

**Rules.** Every fact below comes from a page or file actually read on 2026-11-21 (dataset metadata files read from
the OpenNeuro GitHub mirrors, sizes from the OpenNeuro API). "Not read" means the source was blocked; nothing was
filled in from memory. No dataset was downloaded or added to `dataset_registry.py`.

## Ranked for the device goal

| rank | dataset | pain type | labels | EEG | size | licence | what it would answer |
|---|---|---|---|---|---|---|---|
| **1** | **OpenNeuro ds008349**, "A comprehensive physiological dataset of pain and aversive modalities for pain biomarkers research" (Champagne, Coll et al., Université Laval) | **sustained heat** on the arm (Medoc TSA thermode; three per-person calibrated levels "p50/p100/p150", e.g. 41.7-47.0 deg C for sub-002), ~9 stimuli in a 490 s run, onsets 44-64 s apart; **hot sauce on the tongue** (300 s run); same runs without rating ("passive"); resting eyes open/closed; aversive sound and taste as non-pain controls | **continuous pain rating on a VAS, sampled at 50 Hz** during the "active" runs | 63 ch, 10-10, 1000 Hz, EGI Net Amps 300 | 122 GB total; 0.92 GB per subject; thermal-active run 132 MB per subject (~16.5 GB for all) | CC0 | **Can EEG track ongoing pain continuously, second by second, in new people?** Pain vs non-pain aversive stimuli (specificity). The only verified dataset with continuous ratings. |
| 2 | **OpenNeuro ds006374**, "Expectation effects on repetition suppression in nociception" | brief **contact heat** (events show 0.125 s stimuli at 53 deg C, presented in pairs 1 s apart) | per-stimulus ratings (columns `RatingS1`, `RatingS2`) | 32 ch, 2000 Hz, BrainProducts; eye tracking and physio also recorded | 33 GB | CC0 | Does the stimulus-locked model transfer to a **different stimulus type** (contact heat instead of laser)? |
| 3 | **OpenNeuro ds006921**, "High Density Resting State EEG of Phantom Limb Pain and Controls" (via NEMAR) | chronic (phantom limb) pain vs amputees without it vs pain-free controls; resting ~7 min | session-level pain questionnaires (instrument not stated on the page) | 63-128 ch (page metadata inconsistent) | 62-65 GB | CC0 | Chronic pain vs no pain from resting EEG (person-level, not moment-to-moment). |
| 4 | **Mendeley yj52xrfgtz** (Zolezzi et al., Data in Brief 2023), chronic neuropathic pain | 36 patients, no controls; resting 5 min eyes open + 5 min eyes closed | painDETECT and Brief Pain Inventory per patient | 22 ch, 250 Hz, SMARTING mBrain (mobile) | not stated | dataset licence not stated | Pain severity across patients from resting EEG, on a mobile amplifier. No controls. |
| 5 | **OpenNeuro ds008115**, "ValidPain2" (Bublitz et al., J Crit Care 2025) | ICU patients during endotracheal suctioning (n = 149) and positioning (n = 47) | Behavioral Pain Scale (patients cannot self-report) | **frontal EEG only** (plus nociception monitors) | 139 MB | CC0 | Clinical nociception, but frontal channels only: no Cz/C3/C4. |
| - | PhysioPain (Mendeley mf2cgph9cy, Data in Brief 2025) | self-reported everyday pain (headache, menstrual, back/neck), 93 analysed | per-participant pain type and intensity category | NeuroSky consumer headset: band powers at 1 Hz, no raw EEG | not stated | not stated | Not useful: no raw EEG, no central channels. |
| - | OpenNeuro ds005307, laser-evoked potentials in spinal cord and cortex | laser pulses ~1.7 s apart | no ratings in the event files | 72 ch, 10 kHz | 19 GB | CC0 | No intensity labels. |
| - | Mendeley d3jkkbpcmf (capsaicin, 28 subjects) | 1 h capsaicin patch vs placebo, NRS every 5 min | - | derived Granger-connectivity values only, no EEG | - | CC BY 4.0 | No EEG signal. |

## Checked but not usable or not verifiable

- **Tonic thermal pain, 36 participants, OSF 2mqtb** (Han et al., Eur J Pain 2026): the OSF project requires a sign-in
  and the article page returned 403. Open access not verified.
- **Munich chronic-pain resting EEG** (Ploner group): the cited OSF record (uzgxw) is a preregistration with no files;
  open access not verified.
- **"EEG Pain" cold-pressor set on IEEE DataPort**: page returned 403 (also in a browser). Not read.
- **PainMonit** and the **laser-evoked potential data descriptor** (Nature Scientific Data): pages require a sign-in.
  Not read.
- Other OpenNeuro "pain" datasets found are fMRI or PET (ds005883, ds005839, ds006243, ds005413, ds007135, ds008783,
  ds007347, ds007907) or not EEG (ds006815).

## Recommendation

1. **ds008349, thermal-active runs first (~16.5 GB, all 125 subjects).** It is the only verified source for the
   question this project cannot answer today: can EEG follow ongoing pain continuously? Planned measurement, all
   causal (as the device would run): sliding 1-2 s windows of band power on Cz/C3/C4 and on the full cap, predicting
   the concurrent VAS rating; held-out subjects; report within-person tracking (correlation) and across-person
   accuracy, with and without per-user calibration; compare with a stimulus-temperature-only baseline (the same
   confound check as laser power in `RESULTS.md`). Then the passive runs (same heat, no rating task) and the aversive
   sound and taste runs, to check the signal is about pain rather than attention or arousal.
2. **ds006374 (33 GB)** to test whether the shipped stimulus-locked model transfers to contact heat.
3. Chronic-pain resting data (ds006921, Zolezzi) only if the device goal shifts to person-level screening.

Downloads need the user's approval (size and disk: 208 GB free on 2026-11-21).
