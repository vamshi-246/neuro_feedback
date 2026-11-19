#!/usr/bin/env python3
"""ICA cleaning for the live path, and what skipping it costs (open issue 2, cleaning half).

The training data (`derivatives/rerefer`) went through the lab's chain (OpenNeuro `code/preprocessing_*.m`):
  1-100 Hz band-pass, 48-58 Hz notch, epoch -1..2 s, baseline, manual bad-trial deletion and bad-channel
  interpolation, extended-Infomax ICA, MANUAL rejection of artefact components, 30 Hz low-pass
  (pop_eegfiltnew), average reference.
`derivatives/mark_ica` is the same epochs after ICA with the rejected components only MARKED
(EEG.reject.gcompreject), not removed, and before the 30 Hz low-pass and the average reference.

From mark_ica this script builds, per validation subject, five versions of Cz/C3/C4:
  lab        the rerefer file itself (what the model was trained on)
  lab_repro  mark_ica, lab-marked components removed, 30 Hz low-pass, average reference
             (must reproduce `lab`; checks the filter/reference replication)
  none       mark_ica, NO component removed, 30 Hz low-pass, average reference
             (a live system with the right filters and reference but no ICA)
  auto_lab   lab's ICA decomposition, components marked automatically (frontal-channel EOG proxy +
             MNE muscle detector) instead of by hand
  auto_xfit  the live-path recipe: our own ICA (extended Infomax, MNE), marked automatically, and
             cross-fitted in 4 folds: fitted on 75% of a subject's trials and applied to the other
             25%, rotating, so every trial is cleaned by an ICA that never saw it (as with a separate
             calibration recording; many validation subjects have only 10-30 trials, too few to
             hold out a calibration block)
  none_rej   `none`, but trials with any |Cz/C3/C4| > 100 uV in -0.5..1.0 s rejected (the cheap
             fallback in RTL_REPORT 9.2); scored on the kept trials, coverage reported

ICLabel (mne-icalabel 0.10.0) is evaluated by `iclabel` with two rules fixed on training subjects.
Our own automatic marking is LEARNED from the
lab's own manual marks: `calibrate` fits a balanced logistic regression over 10 per-component features
(frontal and horizontal topography ratios, 1-10 Hz correlation with frontal and F7-F8 proxies, 7-45 Hz
spectral slope, temporal-site ratio, kurtosis, variance share, stimulus-locked SNR, Cz share of the
topography) on 36 TRAINING subjects (4 per dataset),
threshold chosen by subject-grouped CV, saved to outputs/ica_cleaning/marker.json. The same marker is
then applied unchanged to the lab's decomposition (auto_lab) and to our own (auto_xfit).

`evaluate` scores the shipped model (8-bit hardware path) on each version, dataset-macro balanced,
over the same validation trials.

    .venv/bin/python scripts/live/ica_cleaning.py download                # validation, ~3.9 GB
    .venv/bin/python scripts/live/ica_cleaning.py download --calibration  # 36 training subjects
    .venv/bin/python scripts/live/ica_cleaning.py calibrate               # learn the marker
    .venv/bin/python scripts/live/ica_cleaning.py evaluate                # ~30-60 min
    .venv/bin/python scripts/live/ica_cleaning.py nolp                    # adds the no-low-pass score
    .venv/bin/python scripts/live/ica_cleaning.py iclabel                 # ICLabel variants (mne-icalabel)
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO, "scripts", "hardware"))
sys.path.insert(0, os.path.join(REPO, "scripts", "preprocessing"))

CACHE = os.path.join(REPO, "data_cache")
OUT_DIR = os.path.join(REPO, "outputs", "ica_cleaning")
STAGE = "mark_ica"


def mark_ica_paths(ds, sub):
    stem = os.path.join(CACHE, ds, f"{sub}_{STAGE}")
    return stem + ".set", stem + ".fdt"


def mark_ica_urls(ds, sub):
    from dataset_registry import REGISTRY
    spec = REGISTRY[ds]
    base = f"https://s3.amazonaws.com/openneuro.org/{ds}/derivatives/{STAGE}/{sub}_{spec.task_label}"
    return base + ".set", base + ".fdt"


def calibration_subjects(per_dataset=4):
    """A few TRAINING subjects per dataset, for learning the automatic marker from the lab's marks."""
    from reference_mismatch import split_subjects
    tr, _ = split_subjects()
    out = []
    for ds in sorted({d for d, _ in tr}):
        subs = [k for k in tr if k[0] == ds]
        idx = np.linspace(0, len(subs) - 1, per_dataset).round().astype(int)
        out += [subs[i] for i in sorted(set(idx.tolist()))]
    return out


def download(args):
    import val_split as vs
    from build_dataset import _download
    jobs = []
    keys = calibration_subjects() if args.calibration else vs.validation_subjects()
    for ds, sub in keys:
        for url, dest in zip(mark_ica_urls(ds, sub), mark_ica_paths(ds, sub)):
            jobs.append((url, dest))
    done, t0, fails = 0, time.time(), []
    with ThreadPoolExecutor(args.workers) as pool:
        futs = {pool.submit(_download, u, d): (u, d) for u, d in jobs}
        for f in as_completed(futs):
            done += 1
            try:
                f.result()
            except Exception as exc:                       # noqa: BLE001 - log and continue
                fails.append((futs[f][1], repr(exc)))
            if done % 20 == 0 or done == len(jobs):
                print(f"  {done}/{len(jobs)} files ({time.time() - t0:.0f}s), {len(fails)} failed",
                      flush=True)
    for d, e in fails:
        print("  FAILED", d, e)
    sys.exit(1 if fails else 0)


# ------------------------------------------------------------------ lab chain, replicated

CANON = ["Cz", "C3", "C4", "Fp1", "Fpz", "Fp2", "AF3", "AF4", "F7", "F8", "T7", "T8", "TP7", "TP8",
         "FT7", "FT8", "TP9", "TP10", "M1", "M2"]
_CANON = {c.upper(): c for c in CANON}


def canonical(label):
    """Case-insensitive channel names, like eeglab_io.pick_channels (some files use 'CZ', 'FP1')."""
    lab = str(label).strip()
    return _CANON.get(lab.upper(), lab)


def load_eeglab(set_path):
    """Full EEGLAB epoched file: data [ch, pnts, trials] (uV), labels, and the ICA fields."""
    import scipy.io as sio
    m = sio.loadmat(set_path, squeeze_me=True, struct_as_record=False)
    E = m["EEG"] if "EEG" in m else None
    g = (lambda k: getattr(E, k)) if E is not None else (lambda k: m[k])
    nb, pn, tr = int(g("nbchan")), int(g("pnts")), int(g("trials"))
    dat = g("data")
    if isinstance(dat, str):
        fdt = os.path.join(os.path.dirname(set_path), os.path.basename(dat))
        if not os.path.exists(fdt):                       # cache names differ from the .set's datfile
            fdt = os.path.splitext(set_path)[0] + ".fdt"
        dat = np.fromfile(fdt, dtype="<f4").reshape((nb, pn, tr), order="F")
    rej = np.atleast_1d(g("reject").gcompreject).astype(bool)
    return dict(
        data=np.asarray(dat, dtype=np.float64).reshape(nb, pn, tr),
        labels=[canonical(c.labels) for c in np.atleast_1d(g("chanlocs"))],
        weights=np.atleast_2d(g("icaweights")).astype(np.float64),
        sphere=np.atleast_2d(g("icasphere")).astype(np.float64),
        winv=np.atleast_2d(g("icawinv")).astype(np.float64),
        chansind=np.atleast_1d(g("icachansind")).astype(int) - 1,
        reject=rej, srate=float(g("srate")))


def remove_components(x, ica, comps):
    """pop_subcomp: x - winv[:, comps] @ (W S x[chansind])[comps]. x: [ch, pnts, trials]."""
    if len(comps) == 0:
        return x.copy()
    ci = ica["chansind"]
    xc = x[ci].reshape(len(ci), -1)
    act = (ica["weights"] @ ica["sphere"])[comps] @ xc
    out = x.copy()
    out[ci] = (xc - ica["winv"][:, comps] @ act).reshape(len(ci), x.shape[1], x.shape[2])
    return out


def eegfiltnew_lowpass(fs, edge=30.0):
    """pop_eegfiltnew(EEG, 'hicutoff', edge) default design: Hamming-windowed sinc (firws)."""
    df = min(max(edge * 0.25, 2.0), fs / 2 - edge)          # transition band width
    order = int(np.ceil(3.3 / (df / fs) / 2) * 2)            # Hamming: 3.3 / df, rounded to even
    fc = (edge + df / 2) / fs                                 # -6 dB cutoff, cycles/sample
    n = np.arange(order + 1) - order / 2
    b = np.sinc(2 * fc * n) * 2 * fc * np.hamming(order + 1)
    return b / b.sum()


def firfilt(x, b):
    """firfilt: causal FIR with group-delay compensation, edges padded with the end samples
    (per epoch), i.e. zero-phase 'same' convolution on edge-padded data. x: [ch, pnts, trials]."""
    from scipy.signal import lfilter
    gd = (len(b) - 1) // 2
    pad = np.concatenate([np.repeat(x[:, :1], gd, 1), x, np.repeat(x[:, -1:], gd, 1)], axis=1)
    y = lfilter(b, 1.0, pad, axis=1)
    return y[:, 2 * gd:2 * gd + x.shape[1]]


def lab_tail(x):
    """30 Hz low-pass then average reference over all channels (the lab's last two steps)."""
    y = firfilt(x, eegfiltnew_lowpass(1000.0))
    return y - y.mean(axis=0, keepdims=True)


# ------------------------------------------------------------------ automatic marking

def _band(x, lo, hi, axis=1):
    from scipy.signal import butter, sosfiltfilt
    return sosfiltfilt(butter(4, [lo / 500.0, hi / 500.0], btype="bandpass", output="sos"), x, axis=axis)


FEATURES = ["log_frontal_ratio", "log_horizontal_ratio", "corr_frontal_1_10Hz", "corr_horizontal_1_10Hz",
            "spectral_slope_7_45Hz", "log_temporal_ratio", "log_kurtosis", "log_variance_share",
            "log_evoked_snr", "log_central_share"]
MARKER = os.path.join(OUT_DIR, "marker.json")


def component_features(sources, mixing, x, labels):
    """Per-component features. sources [k, pnts, trials], mixing [ch, k], x [ch, pnts, trials]."""
    from scipy.signal import welch
    from scipy.stats import kurtosis
    k = sources.shape[0]
    A = np.abs(mixing)
    idx = lambda names: [labels.index(c) for c in names if c in labels]     # noqa: E731
    cen = A[idx(("Cz", "C3", "C4"))].mean(0) + 1e-12
    front = A[idx(("Fp1", "Fpz", "Fp2"))].mean(0) if idx(("Fp1", "Fpz", "Fp2")) else A[idx(("AF3", "AF4"))].mean(0)
    hz = (np.abs(mixing[labels.index("F7")] - mixing[labels.index("F8")])
          if "F7" in labels and "F8" in labels else np.zeros(k))
    temp = A[idx(("T7", "T8", "TP7", "TP8", "FT7", "FT8", "TP9", "TP10", "M1", "M2"))].mean(0)
    src = _band(sources, 1, 10).reshape(k, -1)
    src = (src - src.mean(1, keepdims=True)) / (src.std(1, keepdims=True) + 1e-12)

    def corr_with(p):
        v = _band(p[None], 1, 10).reshape(-1)
        v = (v - v.mean()) / (v.std() + 1e-12)
        return np.abs(src @ v / v.size)
    fr_ch = idx(("Fp1", "Fpz", "Fp2")) or idx(("AF3", "AF4"))
    c_front = corr_with(x[fr_ch].mean(0))
    c_hz = (corr_with(x[labels.index("F7")] - x[labels.index("F8")])
            if "F7" in labels and "F8" in labels else np.zeros(k))
    f, P = welch(np.transpose(sources, (0, 2, 1)), fs=1000.0, nperseg=1000, axis=2)
    P = P.mean(axis=1)
    band = (f >= 7) & (f <= 45)
    slope = np.array([np.polyfit(np.log10(f[band]), np.log10(P[i, band] + 1e-30), 1)[0] for i in range(k)])
    kurt = kurtosis(np.transpose(sources, (0, 2, 1)).reshape(k, -1), axis=1)
    var = (mixing ** 2).sum(0) * sources.reshape(k, -1).var(1)
    var = var / var.sum()
    # stimulus-locked strength: trial-averaged 1-30 Hz source, RMS over 0-600 ms after onset vs the
    # RMS of the same average over the 500 ms baseline (onset taken as sample 1000 or 1100)
    onset = onset_of(x.shape[1])
    avg = _band(sources, 1, 30).mean(axis=2)
    post = np.sqrt((avg[:, onset:onset + 600] ** 2).mean(1))
    base = np.sqrt((avg[:, onset - 500:onset] ** 2).mean(1)) + 1e-12
    central = A[idx(("Cz",))].mean(0) / (A.mean(0) + 1e-12)
    F = np.column_stack([np.log(front / cen + 1e-12), np.log(hz / cen + 1e-12), c_front, c_hz, slope,
                         np.log(temp / cen + 1e-12), np.log(np.maximum(kurt, 0) + 1.0),
                         np.log(var + 1e-12), np.log((post + 1e-9) / (base + 1e-9)),
                         np.log(central + 1e-12)])
    # all-zero (rank-deficient) components give non-finite ratios; clamp them to neutral finite values
    return np.clip(np.nan_to_num(F, nan=0.0, posinf=30.0, neginf=-30.0), -30.0, 30.0)


_ONSET = {}


def onset_of(pnts):
    """Stimulus sample within the epoch for the subject being processed (set by the caller)."""
    return _ONSET.get("onset", 1000)


_MARKER_CACHE = {}


def auto_mark(sources, mixing, x, labels):
    """Indices of components the learned marker (marker.json) would remove."""
    if "m" not in _MARKER_CACHE:
        with open(MARKER, encoding="utf-8") as fh:
            _MARKER_CACHE["m"] = json.load(fh)
    m = _MARKER_CACHE["m"]
    F = component_features(sources, mixing, x, labels)
    z = ((F - np.array(m["mean"])) / np.array(m["sd"])) @ np.array(m["coef"]) + m["intercept"]
    return np.flatnonzero(z > m["threshold"]).tolist()


def _set_onset(ds):
    from dataset_registry import REGISTRY
    _ONSET["onset"] = int(round(REGISTRY[ds].pre_stim_s * 1000))


def _lab_components(ds, sub):
    _set_onset(ds)
    mi = load_eeglab(mark_ica_paths(ds, sub)[0])
    x = mi["data"]
    ci = mi["chansind"]
    src = ((mi["weights"] @ mi["sphere"]) @ x[ci].reshape(len(ci), -1)).reshape(-1, x.shape[1], x.shape[2])
    mix = np.zeros((len(mi["labels"]), src.shape[0]))
    mix[ci] = mi["winv"]
    F = component_features(src, mix, x, mi["labels"])
    return F, mi["reject"][: src.shape[0]], f"{ds}/{sub}"


def calibrate(args):
    """Learn the marker from the lab's manual component marks on TRAINING subjects only."""
    from multiprocessing import Pool
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    subs = calibration_subjects()
    with Pool(args.workers) as pool:
        parts = pool.starmap(_lab_components, subs)
    F = np.vstack([p[0] for p in parts])
    y = np.concatenate([p[1] for p in parts]).astype(int)
    g = np.concatenate([[p[2]] * len(p[1]) for p in parts])
    mean, sd = F.mean(0), F.std(0) + 1e-12
    Z = (F - mean) / sd

    def fit(Ztr, ytr):
        return LogisticRegression(class_weight="balanced", C=1.0, max_iter=2000).fit(Ztr, ytr)
    # subject-grouped CV decision scores, to choose the threshold and report agreement honestly
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=6).split(Z, y, g):
        oof[te] = fit(Z[tr], y[tr]).decision_function(Z[te])
    best = max(np.linspace(-3, 3, 121), key=lambda t: _f1(y, oof > t))
    m = fit(Z, y)
    pr = oof > best
    rep = {"features": FEATURES, "mean": mean.tolist(), "sd": sd.tolist(), "coef": m.coef_[0].tolist(),
           "intercept": float(m.intercept_[0]), "threshold": float(best),
           "trained_on": [p[2] for p in parts], "components": int(len(y)), "lab_marked": int(y.sum()),
           "cv_grouped_by_subject": {"f1": _f1(y, pr), "precision": float((y[pr] == 1).mean()),
                                     "recall": float(pr[y == 1].mean()), "accuracy": float((pr == y).mean()),
                                     "marked_per_subject_lab": float(y.sum() / len(parts)),
                                     "marked_per_subject_auto": float(pr.sum() / len(parts))}}
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(MARKER, "w", encoding="utf-8") as fh:
        json.dump(rep, fh, indent=2)
    print(json.dumps({k: rep[k] for k in ("components", "lab_marked", "threshold", "cv_grouped_by_subject")},
                     indent=2))
    print("  coef:", dict(zip(FEATURES, np.round(m.coef_[0], 2).tolist())))


def _f1(y, p):
    tp = float(((p == 1) & (y == 1)).sum())
    return 2 * tp / max(float(p.sum() + y.sum()), 1.0)


# ------------------------------------------------------------------ ICLabel

ICLABEL_CLASSES = ["brain", "muscle artifact", "eye blink", "heart beat", "line noise", "channel noise",
                   "other"]


def to_epochs(x, labels):
    """[ch, pnts, trials] uV -> MNE EpochsArray, standard_1005 positions (case-insensitive), CAR."""
    import mne
    mne.set_log_level("ERROR")
    ep = mne.EpochsArray(np.transpose(x, (2, 0, 1)) * 1e-6, mne.create_info(labels, 1000.0, "eeg"))
    ep.set_montage("standard_1005", match_case=False, on_missing="ignore")
    with ep.info._unlock():
        ep.info["highpass"], ep.info["lowpass"] = 1.0, 100.0   # the mark_ica data are 1-100 Hz
    return ep.set_eeg_reference("average")


def iclabel_proba(ep, ica):
    """ICLabel class probabilities [k, 7]. As EEGLAB's ICLabel: channels without a scalp position
    (e.g. ECG in ds005280) are left out of the topography only; activations use every channel."""
    from mne_icalabel.iclabel import features as F
    from mne_icalabel.iclabel.network import run_iclabel
    icawinv, _ = F._retrieve_eeglab_icawinv(ica)
    icaact = F._compute_ica_activations(ep, ica)
    pos = {ch["ch_name"]: ch["loc"][:3] for ch in ep.info["chs"]}
    keep = [i for i, n in enumerate(ica.ch_names) if np.all(np.isfinite(pos[n])) and np.any(pos[n] != 0)]
    topo = F._eeg_topoplot(ep, icawinv[keep], [ica.ch_names[i] for i in keep])
    psd = F._eeg_rpsd(ep, ica, icaact)
    autocorr = F._eeg_autocorr_fftw(ep, ica, icaact)
    # backend=None: the library default "pytorch" fails its own option check in mne-icalabel 0.10.0
    return np.asarray(run_iclabel(topo * 0.99, psd * 0.99, autocorr * 0.99, backend=None))


def iclabel_reject(proba, rule):
    """Components to remove. Both rules were fixed from the 36 TRAINING subjects
    (outputs/ica_cleaning/iclabel_rules_vs_lab_training.json), never from validation:
    'argmax'  top class is not brain/other: the usual default, best F1 against the lab's marks
    'eye_p80' eye-blink probability > 0.8: highest precision, fewest removals (least ERP risk)"""
    if rule == "argmax":
        return np.flatnonzero(~np.isin(proba.argmax(1), [0, 6])).tolist()
    return np.flatnonzero(proba[:, 2] > 0.8).tolist()


ICL_RULES = ("argmax", "eye_p80")


def _iclabel_subject(key):
    """ICLabel variants on one validation subject: on the lab's decomposition and on our own
    4-fold cross-fitted extended Infomax, each with both rules."""
    import mne
    import hw_common as hc
    import val_split as vs
    mne.set_log_level("ERROR")
    ds, sub = key
    data, onset, epochs, labels_cls = vs.load_validation_subject(ds, sub)
    path = mark_ica_paths(ds, sub)[0]
    mi = load_eeglab(path)
    labels = mi["labels"]
    x = mi["data"][:, :, np.asarray(epochs) - 1]
    pick = [labels.index(c) for c in hc.CHANNELS]
    pr = iclabel_proba(to_epochs(x, labels), lab_ica_mne(path))
    out, counts = {}, {}
    for r in ICL_RULES:
        bad = iclabel_reject(pr, r)
        counts[f"lab_{r}"] = len(bad)
        out[f"iclabel_lab_{r}"] = lab_tail(remove_components(x, mi, np.array(bad, int)))[pick]
    n = x.shape[2]
    nf = min(4, n)
    fold = np.random.default_rng(0).permutation(n) % nf
    xf = {r: np.empty_like(x) for r in ICL_RULES}
    for r in ICL_RULES:
        counts[f"xfit_{r}"] = 0
    for f in range(nf):
        test = fold == f
        rank = int(min(np.linalg.matrix_rank(x[:, :, ~test].reshape(len(labels), -1)[:, ::7]),
                       len(labels) - 1, 40))
        ica = mne.preprocessing.ICA(n_components=rank, method="infomax", fit_params=dict(extended=True),
                                    random_state=97, max_iter=500)
        ep_fit = to_epochs(x[:, :, ~test], labels)
        ica.fit(ep_fit)
        prf = iclabel_proba(ep_fit, ica)
        ep_app = to_epochs(x[:, :, test], labels)
        for r in ICL_RULES:
            bad = iclabel_reject(prf, r)
            counts[f"xfit_{r}"] += len(bad) / nf
            xf[r][:, :, test] = np.transpose(ica.apply(ep_app.copy(), exclude=bad).get_data(), (1, 2, 0)) * 1e6
    for r in ICL_RULES:
        out[f"iclabel_xfit_{r}"] = lab_tail(xf[r])[pick]
    feats = {k: hc.float_features(v, onset) for k, v in out.items()}
    return dict(feats=feats, label=labels_cls, dataset=np.array([ds] * n), counts=counts)


def _safe_iclabel(key):
    try:
        return _iclabel_subject(key)
    except Exception as exc:                                  # noqa: BLE001 - logged, run continues
        return f"{key[0]}/{key[1]}: {exc!r}"


def iclabel_eval(args):
    """Score the ICLabel variants on the validation set; merge into ica_cleaning.json."""
    from multiprocessing import Pool
    import hw_common as hc
    import val_split as vs
    import winning_config as wc
    from reference_mismatch import hw_predict
    parts, failed, t0 = [], [], time.time()
    subs = vs.validation_subjects()
    with Pool(args.workers) as pool:
        for i, p in enumerate(pool.imap_unordered(_safe_iclabel, subs)):
            (parts if isinstance(p, dict) else failed).append(p)
            if not isinstance(p, dict):
                print("  FAILED", p, flush=True)
            print(f"  {i + 1}/{len(subs)} subjects ({time.time() - t0:.0f}s)", flush=True)
    m = hc.load_model()
    W, b = np.array(m["folded_form"]["W_eff"]), np.array(m["folded_form"]["b_eff"])
    lo = np.array([c["quantizer_low"] for c in m["columns"]])
    hi = np.array([c["quantizer_high"] for c in m["columns"]])
    y = np.concatenate([p["label"] for p in parts])
    d = np.concatenate([p["dataset"] for p in parts])
    names = list(parts[0]["feats"])
    res = {"trials": int(y.size), "subjects": len(parts), "failed_subjects": failed,
           "dataset_macro": {}, "components_removed_mean": {}}
    for k in names:
        pred = hw_predict(np.concatenate([p["feats"][k] for p in parts]), W, b, lo, hi)
        res["dataset_macro"][k] = wc.dataset_macro(y, pred, d)[0]
    for c in parts[0]["counts"]:
        res["components_removed_mean"][c] = float(np.mean([p["counts"][c] for p in parts]))
    print(json.dumps(res, indent=2))
    path = os.path.join(OUT_DIR, "ica_cleaning.json")
    with open(path, encoding="utf-8") as fh:
        r = json.load(fh)
    r["iclabel"] = res
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(r, fh, indent=2)


def lab_ica_mne(set_path):
    import mne
    mne.set_log_level("ERROR")
    ica = mne.preprocessing.read_ica_eeglab(set_path)
    ica.ch_names = [canonical(c) for c in ica.ch_names]
    return ica


# ------------------------------------------------------------------ per-subject evaluation

def _mne_ica_clean(x_fit, x_apply, labels, seed=97):
    """Fit extended Infomax on x_fit, mark automatically, remove from x_apply. [ch, pnts, trials]."""
    import mne
    mne.set_log_level("ERROR")
    info = mne.create_info(labels, 1000.0, "eeg")
    ep_fit = mne.EpochsArray(np.transpose(x_fit, (2, 0, 1)) * 1e-6, info, verbose=False)
    ep_app = mne.EpochsArray(np.transpose(x_apply, (2, 0, 1)) * 1e-6, info, verbose=False)
    rank = int(min(np.linalg.matrix_rank(x_fit.reshape(len(labels), -1)[:, ::7]), len(labels) - 1, 40))
    ica = mne.preprocessing.ICA(n_components=rank, method="infomax", fit_params=dict(extended=True),
                                random_state=seed, max_iter=500)
    ica.fit(ep_fit)
    src = np.transpose(ica.get_sources(ep_fit).get_data(), (1, 2, 0))
    bad = auto_mark(src, ica.get_components(), x_fit, labels)
    out = ica.apply(ep_app.copy(), exclude=bad).get_data() * 1e6
    return np.transpose(out, (1, 2, 0)), len(bad), rank


def _evaluate_subject(key):
    import hw_common as hc
    import val_split as vs
    ds, sub = key
    _set_onset(ds)
    data, onset, epochs, labels_cls = vs.load_validation_subject(ds, sub)
    if data.shape[2] == 0:
        return None
    keep = np.asarray(epochs) - 1
    mi = load_eeglab(mark_ica_paths(ds, sub)[0])
    labels = mi["labels"]
    x = mi["data"][:, :, keep]
    pick = [labels.index(c) for c in hc.CHANNELS]
    lab_rej = np.flatnonzero(mi["reject"])
    ci = mi["chansind"]
    src_lab = ((mi["weights"] @ mi["sphere"]) @ x[ci].reshape(len(ci), -1)).reshape(-1, x.shape[1], x.shape[2])
    mix = np.zeros((len(labels), src_lab.shape[0]))
    mix[ci] = mi["winv"]
    a_bad = auto_mark(src_lab, mix, x, labels)
    a_set, l_set = set(a_bad), set(lab_rej.tolist())

    versions = {
        "lab_repro": lab_tail(remove_components(x, mi, lab_rej))[pick],
        "none": lab_tail(x)[pick],
        "auto_lab": lab_tail(remove_components(x, mi, np.array(a_bad, int)))[pick],
    }
    n = x.shape[2]
    fold = np.random.default_rng(0).permutation(n) % min(4, n)
    xf = np.empty_like(x)
    n_auto = 0
    rank = 0
    for f in range(min(4, n)):
        test = fold == f
        cleaned, nb, rank = _mne_ica_clean(x[:, :, ~test], x[:, :, test], labels)
        xf[:, :, test] = cleaned
        n_auto += nb
    n_auto /= min(4, n) / 2                                  # report per fit, like before (x2 below)
    versions["auto_xfit"] = lab_tail(xf)[pick]

    feats = {k: hc.float_features(v, onset) for k, v in versions.items()}
    feats["lab"] = hc.float_features(data, onset)
    win = slice(onset - 500, onset + 1000)
    raw3 = versions["none"]
    reject = (np.abs(raw3[:, win, :]) > 100.0).any(axis=(0, 1))
    agree = float(np.abs(versions["lab_repro"] - data).max())
    return dict(feats=feats, label=labels_cls, dataset=np.array([ds] * n), reject=reject,
                n_lab=len(lab_rej), n_auto_lab=len(a_bad), n_xfit=n_auto / 2,
                overlap=(len(a_set & l_set), len(a_set), len(l_set)),
                n_ch=len(labels), rank=rank, lab_repro_maxdiff=agree)


def _safe_subject(key):
    try:
        return _evaluate_subject(key)
    except Exception as exc:                                  # noqa: BLE001 - logged, run continues
        return f"{key[0]}/{key[1]}: {exc!r}"


def evaluate(args):
    from multiprocessing import Pool
    import val_split as vs
    import winning_config as wc
    import hw_common as hc
    from reference_mismatch import hw_predict
    subs = vs.validation_subjects()
    if args.limit:
        subs = subs[:: max(1, len(subs) // args.limit)][: args.limit]
    parts, t0 = [], time.time()
    failed = []
    with Pool(args.workers) as pool:
        for i, p in enumerate(pool.imap_unordered(_safe_subject, subs)):
            if isinstance(p, dict):
                parts.append(p)
            elif p is not None:
                failed.append(p)
                print("  FAILED", p, flush=True)
            print(f"  {i + 1}/{len(subs)} subjects ({time.time() - t0:.0f}s)", flush=True)
    model = hc.load_model()
    W = np.array(model["folded_form"]["W_eff"])
    b = np.array(model["folded_form"]["b_eff"])
    lo = np.array([c["quantizer_low"] for c in model["columns"]])
    hi = np.array([c["quantizer_high"] for c in model["columns"]])
    y = np.concatenate([p["label"] for p in parts])
    d = np.concatenate([p["dataset"] for p in parts])
    rej = np.concatenate([p["reject"] for p in parts])
    names = ["lab", "lab_repro", "none", "auto_lab", "auto_xfit"]
    pred = {k: hw_predict(np.concatenate([p["feats"][k] for p in parts]), W, b, lo, hi) for k in names}
    res = {
        "trials": int(y.size), "subjects": len(parts), "failed_subjects": failed,
        "dataset_macro": {k: wc.dataset_macro(y, pred[k], d)[0] for k in names},
        "same_class_as_lab": {k: float((pred[k] == pred["lab"]).mean()) for k in names},
        "none_rej": {"kept_fraction": float((~rej).mean()),
                     "dataset_macro_kept": wc.dataset_macro(y[~rej], pred["none"][~rej], d[~rej])[0],
                     "lab_on_same_kept_trials": wc.dataset_macro(y[~rej], pred["lab"][~rej], d[~rej])[0]},
        "components_removed_mean": {
            "lab_manual": float(np.mean([p["n_lab"] for p in parts])),
            "auto_on_lab_ica": float(np.mean([p["n_auto_lab"] for p in parts])),
            "auto_xfit_per_fold": float(np.mean([p["n_xfit"] for p in parts]))},
        "auto_vs_lab_marks_on_lab_ica": {
            "precision": float(sum(p["overlap"][0] for p in parts) / max(1, sum(p["overlap"][1] for p in parts))),
            "recall": float(sum(p["overlap"][0] for p in parts) / max(1, sum(p["overlap"][2] for p in parts)))},
        "lab_repro_max_abs_diff_uV": float(max(p["lab_repro_maxdiff"] for p in parts)),
        "per_dataset": {k: {ds: round(float(wc.dataset_macro(y[d == ds], pred[k][d == ds], d[d == ds])[0]), 4)
                            for ds in sorted(set(d.tolist()))} for k in names},
    }
    print(json.dumps({k: v for k, v in res.items() if k != "per_dataset"}, indent=2))
    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, "ica_cleaning.json" if not args.limit else "ica_cleaning_subset.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)
    print("  ->", out)


def _nolp_subject(key):
    import hw_common as hc
    import val_split as vs
    ds, sub = key
    data, onset, epochs, lab = vs.load_validation_subject(ds, sub)
    mi = load_eeglab(mark_ica_paths(ds, sub)[0])
    x = mi["data"][:, :, np.asarray(epochs) - 1]
    pick = [mi["labels"].index(c) for c in hc.CHANNELS]
    return hc.float_features((x - x.mean(0, keepdims=True))[pick], onset), lab, np.array([ds] * len(lab))


def nolp(args):
    """`none` without the 30 Hz low-pass: 1-100 Hz + notch data, average reference only."""
    from multiprocessing import Pool
    import hw_common as hc
    import val_split as vs
    import winning_config as wc
    from reference_mismatch import hw_predict
    with Pool(args.workers) as pool:
        parts = pool.map(_nolp_subject, vs.validation_subjects())
    m = hc.load_model()
    W, b = np.array(m["folded_form"]["W_eff"]), np.array(m["folded_form"]["b_eff"])
    lo = np.array([c["quantizer_low"] for c in m["columns"]])
    hi = np.array([c["quantizer_high"] for c in m["columns"]])
    F = np.vstack([q[0] for q in parts])
    y = np.concatenate([q[1] for q in parts])
    d = np.concatenate([q[2] for q in parts])
    mac = wc.dataset_macro(y, hw_predict(F, W, b, lo, hi), d)[0]
    print("none, no 30 Hz low-pass:", round(mac, 4))
    path = os.path.join(OUT_DIR, "ica_cleaning.json")
    with open(path, encoding="utf-8") as fh:
        r = json.load(fh)
    r["dataset_macro"]["none_without_30Hz_lowpass"] = mac
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(r, fh, indent=2)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    d = sp.add_parser("download")
    d.add_argument("--workers", type=int, default=6)
    d.add_argument("--calibration", action="store_true",
                   help="training subjects for the marker instead of validation subjects")
    c = sp.add_parser("calibrate")
    c.add_argument("--workers", type=int, default=8)
    e = sp.add_parser("evaluate")
    e.add_argument("--workers", type=int, default=10)
    e.add_argument("--limit", type=int, default=0, help="spread-out subset of N subjects")
    il = sp.add_parser("iclabel")
    il.add_argument("--workers", type=int, default=11)
    n = sp.add_parser("nolp")
    n.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    {"download": download, "calibrate": calibrate, "evaluate": evaluate, "nolp": nolp,
     "iclabel": iclabel_eval}[a.cmd](a)


if __name__ == "__main__":
    main()
