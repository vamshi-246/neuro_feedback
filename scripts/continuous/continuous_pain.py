#!/usr/bin/env python3
"""Can EEG track ongoing pain, second by second, in new people? OpenNeuro ds008349 (CC0), task thermalactive.

Protocol (read from the files): one 500 s run per subject, the thermode held continuously at three per-subject
levels (stim codes 50/100/150, e.g. 41.6/44.3/46.3 deg C), 9 blocks of 44-64 s in the SAME order for every subject
(p50 p150 p100 p50 p150 p100 p150 p50 p100), continuous VAS rating on a slider. Channels 'rating', 'stim',
'thermode' are recorded with the EEG at 1 kHz. 63 EEG channels, online reference FCz (not stored), mains 60 Hz.

Because the block order is fixed, time-in-run predicts the level for everyone, and slow EEG drift could fake
"pain tracking". The analysis therefore leans on tests drift cannot pass (see score()).

Causal pipeline (as a device would run): 1 Hz high-pass (4th-order Butterworth, sosfilt), 60 Hz notch, average
reference over the 63 channels, then per channel causal band-pass + mean square over a 2 s window every 1 s, log:
delta 1-4, theta 4-8, alpha 8-13, beta 13-30, gamma 30-45 Hz. Per window: features (63 x 5), rating, thermode,
stim, time at the window end.

Pre-registered (before any result): exclude subjects whose thermalactive rating is the 999 placeholder or missing;
held-out split = 25% of the remaining subjects, seed 20261121, written to outputs/continuous_pain/split.json on first
run and never changed.

    .venv/bin/python scripts/continuous/continuous_pain.py extract [--task thermalactive|thermalpassive]
    .venv/bin/python scripts/continuous/continuous_pain.py score
"""
import argparse
import glob
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy.signal import butter, iirnotch, sosfilt, tf2sos

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA = os.path.join(REPO, "data_cache", "ds008349")
OUT = os.path.join(REPO, "outputs", "continuous_pain")
CACHE = os.path.join(OUT, "cache")
FS = 1000
WIN, STEP = 2000, 1000
NON_EEG = {"HEOG", "VEOG", "ECG", "GSR", "EOG", "rating", "stim", "thermode"}
BANDS = [("delta", 1, 4), ("theta", 4, 8), ("alpha", 8, 13), ("beta", 13, 30), ("gamma", 30, 45)]


def subject_ids(task):
    return sorted(os.path.basename(os.path.dirname(os.path.dirname(p)))
                  for p in glob.glob(os.path.join(DATA, "sub-*", "eeg", f"*_task-{task}_eeg.vhdr")))


def _extract(job):
    import mne
    sub, task = job
    path = os.path.join(DATA, sub, "eeg", f"{sub}_task-{task}_eeg.vhdr")
    raw = mne.io.read_raw_brainvision(path, preload=True, verbose="error")
    # some files type HEOG/VEOG/ECG/GSR as "eeg": keep only the 63 cap electrodes (they also must stay out of the
    # average reference)
    eeg_names = [c for c, t in zip(raw.ch_names, raw.get_channel_types())
                 if t == "eeg" and c not in NON_EEG]
    assert len(eeg_names) == 63, (sub, len(eeg_names))
    x = raw.get_data(picks=eeg_names) * 1e6                                   # uV
    misc = {n: (raw.get_data(picks=[n])[0] if n in raw.ch_names else None) for n in ("rating", "stim", "thermode")}
    x = sosfilt(butter(4, 1.0, "highpass", fs=FS, output="sos"), x, axis=1)
    b, a = iirnotch(60.0, 30.0, fs=FS)
    x = sosfilt(tf2sos(b, a), x, axis=1)
    x = x - x.mean(axis=0, keepdims=True)                                    # average reference (63 ch, no FCz)
    T = x.shape[1]
    ends = np.arange(WIN, T + 1, STEP)
    feats = np.empty((ends.size, len(eeg_names), len(BANDS)), np.float32)
    for k, (_, lo, hi) in enumerate(BANDS):
        y = sosfilt(butter(4, [lo, hi], "bandpass", fs=FS, output="sos"), x, axis=1) ** 2
        c = np.concatenate([np.zeros((y.shape[0], 1)), np.cumsum(y, axis=1)], axis=1)
        feats[:, :, k] = np.log((c[:, ends] - c[:, ends - WIN]) / WIN + 1e-6).T
    out = dict(sub=sub, task=task, ch=np.array(eeg_names), feats=feats, t=ends / FS)
    for n, v in misc.items():
        out[n] = v[ends - 1] if v is not None else np.full(ends.size, np.nan)
    np.savez_compressed(os.path.join(CACHE, f"{sub}_{task}.npz"), **out)
    return sub, ends.size


def extract(a):
    os.makedirs(CACHE, exist_ok=True)
    subs = [s for s in subject_ids(a.task) if not os.path.exists(os.path.join(CACHE, f"{s}_{a.task}.npz"))]
    t0 = time.time()
    with Pool(a.workers, maxtasksperchild=4) as pool:
        for i, (s, n) in enumerate(pool.imap_unordered(_extract, [(s, a.task) for s in subs])):
            if (i + 1) % 10 == 0 or i + 1 == len(subs):
                print(f"  {i + 1}/{len(subs)} {s} {n} windows ({time.time() - t0:.0f}s)", flush=True)


def split():
    path = os.path.join(OUT, "split.json")
    if os.path.exists(path):
        return json.load(open(path))
    import pandas as pd
    p = pd.read_csv(os.path.join(DATA, "participants.tsv"), sep="\t")
    issues = dict(zip(p["participant_id"], p.get("thermalactive_import_issues", [None] * len(p))))
    keep, excluded = [], {}
    for s in subject_ids("thermalactive"):
        z = np.load(os.path.join(CACHE, f"{s}_thermalactive.npz"))
        r = z["rating"]
        why = None
        if "999" in str(issues.get(s, "")) or not np.isfinite(r).all() or (r >= 999).any():
            why = "rating placeholder/missing"
        elif np.nanstd(r) == 0:
            why = "rating constant"
        if why:
            excluded[s] = why
        else:
            keep.append(s)
    rng = np.random.default_rng(20261121)
    held = sorted(rng.choice(keep, int(round(0.25 * len(keep))), replace=False).tolist())
    out = dict(rule="exclude rating 999 placeholder/missing/constant; 25% held out, seed 20261121, fixed "
                    "before any result", dev=sorted(set(keep) - set(held)), held_out=held, excluded=excluded)
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(path, "w"), indent=2)
    return out


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    e = sp.add_parser("extract")
    e.add_argument("--task", default="thermalactive")
    e.add_argument("--workers", type=int, default=6)
    sp.add_parser("split")
    sp.add_parser("score")
    sp.add_parser("passive")
    sp.add_parser("controls")
    a = ap.parse_args()
    if a.cmd == "extract":
        extract(a)
    elif a.cmd == "split":
        print(json.dumps({k: (v if k != "dev" else len(v)) for k, v in split().items()}, indent=1))
    elif a.cmd == "controls":
        import continuous_score
        continuous_score.controls()
    elif a.cmd == "passive":
        import continuous_score
        continuous_score.passive_transfer()
    else:
        import continuous_score
        continuous_score.score()


if __name__ == "__main__":
    main()
