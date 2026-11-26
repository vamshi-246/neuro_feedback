#!/usr/bin/env python3
"""Does the shipped stimulus-locked model say anything useful when fed fake triggers on ongoing pain?

The user's idea (2026-11-26): cut the stream into consecutive 1,500-sample blocks and declare a fake stimulus at
sample 500 of each, so the core classifies continuously. Tested on OpenNeuro ds008349 thermalactive (123 subjects,
sustained heat at three levels, continuous pain rating; see continuous_pain.py). No training: the shipped model
(deployment JSON, hardware path: 8-bit codes, folded weights; the float path equals the golden class on 100% of
validation trials) is applied as is.

Input made to resemble the training data at Cz/C3/C4: average reference over the 63 channels, 1-100 Hz band-pass and
60 Hz notch (zero-phase, like the lab's preprocessing), then the 3 s epoch around each fake trigger (1 s pre, 2 s
post, as the bitstream buffers) through hw_common.float_features. Every fake trigger is scored, although the board
would drop every second one (a trigger during the previous 2 s capture is ignored).

Per subject: Spearman r between the model's score (logit High - logit Low) and the mean rating over the 2 s after the
trigger; circular-shift null (200); 3-level agreement of the predicted class with the heat level (Low<->50,
Moderate<->100, High<->150); class shares. Plus the same with the subject's own rating terciles as the target.

    .venv/bin/python scripts/continuous/fake_trigger_test.py
"""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [os.path.join(REPO, "scripts", d) for d in ("continuous", "analysis", "hardware", "preprocessing")]
import continuous_pain as cp  # noqa: E402

BLOCK, AT = 1500, 500
PRE, POST = 1000, 2000
SHIFTS = 200


def _subject(sub):
    import mne
    from scipy.signal import butter, iirnotch, sosfiltfilt, filtfilt
    from scipy.stats import spearmanr
    import hw_common as hc
    import trial_table as tt
    path = os.path.join(cp.DATA, sub, "eeg", f"{sub}_task-thermalactive_eeg.vhdr")
    raw = mne.io.read_raw_brainvision(path, preload=True, verbose="error")
    names = [c for c, t in zip(raw.ch_names, raw.get_channel_types()) if t == "eeg" and c not in cp.NON_EEG]
    x = raw.get_data(picks=names) * 1e6
    rating = raw.get_data(picks=["rating"])[0]
    stim = np.round(raw.get_data(picks=["stim"])[0])
    x = x - x.mean(axis=0, keepdims=True)
    x = sosfiltfilt(butter(4, [1, 100], "bandpass", fs=1000, output="sos"), x, axis=1)
    b, a = iirnotch(60.0, 30.0, fs=1000)
    x = filtfilt(b, a, x, axis=1)
    pick = x[[names.index(c) for c in ("Cz", "C3", "C4")]]
    T = pick.shape[1]
    onsets = [s + AT for s in range(0, T, BLOCK) if s + AT - PRE >= 0 and s + AT + POST <= T]
    ep = np.stack([pick[:, o - PRE:o + POST] for o in onsets], axis=2)
    L = tt.logits(hc.float_features(ep, PRE), *tt.deployed())
    cls = np.argmax(L, 1)
    score = L[:, 2] - L[:, 0]
    r_win = np.array([rating[o:o + POST].mean() for o in onsets])
    lvl = np.array([np.median(stim[o:o + POST]) for o in onsets])
    valid = np.isin(lvl, [50, 100, 150]) & (np.array(onsets) > 30000)
    s, rw, lv, c = score[valid], r_win[valid], lvl[valid].astype(int), cls[valid]
    rng = np.random.default_rng(int(sub[4:]))
    rho = float(spearmanr(s, rw)[0]) if rw.std() > 0 else np.nan
    null = [spearmanr(np.roll(s, rng.integers(5, s.size - 5)), rw)[0] for _ in range(SHIFTS)]
    target = np.searchsorted([75, 125], lv)                      # 50->0, 100->1, 150->2
    terc = np.searchsorted(np.quantile(rw, [1 / 3, 2 / 3]), rw, side="right")
    from sklearn.metrics import balanced_accuracy_score
    return dict(subject=sub, windows=int(valid.sum()), rho=rho,
                beyond_null=bool(rho > np.nanpercentile(null, 95)),
                bal_acc_vs_heat_level=float(balanced_accuracy_score(target, c)),
                bal_acc_vs_rating_tercile=float(balanced_accuracy_score(terc, c)),
                class_share=np.bincount(c, minlength=3).tolist())


def main():
    sp = cp.split()
    subs = sp["dev"] + sp["held_out"]
    with Pool(6, maxtasksperchild=4) as pool:
        rows = pool.map(_subject, subs)
    a = lambda k: np.array([r[k] for r in rows], float)  # noqa: E731
    share = np.sum([r["class_share"] for r in rows], axis=0)
    res = dict(subjects=len(rows), windows=int(a("windows").sum()),
               scheme=f"fake trigger at sample {AT} of every {BLOCK}-sample block; 1 s pre / 2 s post epoch",
               median_spearman_score_vs_rating=round(float(np.nanmedian(a("rho"))), 3),
               frac_subjects_beyond_circular_null=round(float(np.mean(a("beyond_null"))), 3),
               expected_by_chance=0.05,
               mean_bal_acc_vs_heat_level=round(float(np.mean(a("bal_acc_vs_heat_level"))), 3),
               mean_bal_acc_vs_rating_tercile=round(float(np.mean(a("bal_acc_vs_rating_tercile"))), 3),
               chance=round(1 / 3, 3),
               class_share_low_mod_high=[round(float(v / share.sum()), 3) for v in share],
               per_subject=rows)
    os.makedirs(cp.OUT, exist_ok=True)
    with open(os.path.join(cp.OUT, "fake_trigger_test.json"), "w") as fh:
        json.dump(res, fh, indent=2, default=float)
    print(json.dumps({k: v for k, v in res.items() if k != "per_subject"}, indent=2))


if __name__ == "__main__":
    main()
