#!/usr/bin/env python3
"""Continuous-device feasibility, gates 3 and 4: can the device find the stimulus itself?

Gate 3, self-triggering. The ARM chain output (raw recording -> average reference -> DC removal ->
50 Hz notch; already causal) is filtered causally to 1-30 Hz at Cz and scanned with a matched
filter: a 600 ms grand-average laser-evoked template, built from TRAINING subjects' lab epochs
(causally filtered the same way), slides along the stream. A detection is a local maximum of the
least-squares template gain (signal = gain x template; the template is a ~3 uV grand average) above a threshold, with correlation r >= R_MIN, no sample over
100 uV in the window, and a 1.5 s refractory period. Everything is causal: a detection for onset t0
is available at t0 + 600 ms.
    ground truth  the lab's rated trials located in the raw stream by match_triggers (EEG match
                  against the lab epochs; labels and the detector are not involved), on the
                  27-subject continuous subset of the validation split (ds005285: none locatable).
    hit           a detection whose onset estimate lands within +-TOL ms of a located trial.
    false alarm   a detection more than 1.5 s from every event marker in the file (quiet EEG).
                  Detections near other markers (unrated or non-laser stimuli, prompts) are counted
                  separately: they are neither hits nor clean false alarms.
    threshold     leave-one-subject-out: for each subject, the threshold that gives FA_TARGET false
                  alarms per minute on the OTHER subjects. Never tuned on the subject it scores.

Gate 4, end to end without a stimulus marker. For each hit, the 16 features are computed from the
continuous causal stream at the DETECTED onset, with the gate-1 causal model (windows shifted by
the D picked on training subjects, head + bounds refit on causal training features), and compared
with the same model at the TRUE onset and with the shipped zero-phase model on the same trials.
The continuous causal features at the true onset also check gate 1's epoch-padding approximation.

    .venv/bin/python scripts/live/self_trigger.py run      # needs data_cache/continuous/, ~30 min
    .venv/bin/python scripts/live/self_trigger.py score
"""
import argparse
import json
import os
import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy.signal import fftconvolve, sosfilt

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "scripts", "hardware"))
sys.path.insert(0, os.path.join(REPO, "scripts", "preprocessing"))
import arm_chain as ac          # noqa: E402
import causal_filter as cf      # noqa: E402
import hw_common as hc          # noqa: E402

OUT_DIR = os.path.join(REPO, "outputs", "self_trigger")
DET = os.environ.get("SELF_TRIGGER_CH", "cz")      # "cz", "mean3" (mean of Cz, C3, C4) or "peruser"
# peruser: Cz, template = the subject's own average over its first-half trials, scored on the second half
SUFFIX = "" if DET == "cz" else f"_{DET}"
CACHE = os.path.join(OUT_DIR, "cache" + SUFFIX)
TEMPLATE = os.path.join(OUT_DIR, f"template{SUFFIX}.npz")
TPL_LEN = 600
R_MIN = 0.4
REFRACTORY = 1500
QUIET = 1500
ARTIFACT_UV = 100.0
TOLS = [25, 50, 100]
FA_TARGETS = [0.5, 1.0, 2.0, 5.0]
N_TEMPLATE_SUBJECTS = 80


def _template_subject(job):
    ds, sub = job
    data, onset, _, _ = hc.load_subject(ds, sub, with_ratings=True)
    if data.shape[2] == 0:
        return None
    erp = cf.causal(hc.butter_sos(1.0, 30.0), data)                  # (3, samples, trials)
    erp = erp[0] if DET == "cz" else erp.mean(axis=0)
    seg = erp[onset:onset + TPL_LEN] - erp[onset - 500:onset].mean(axis=0)
    return seg.mean(axis=1), data.shape[2]


def build_template(workers):
    from reference_mismatch import split_subjects
    tr, _ = split_subjects()
    rng = np.random.default_rng(20261121)
    pick = [tr[i] for i in sorted(rng.choice(len(tr), N_TEMPLATE_SUBJECTS, replace=False))]
    with Pool(workers) as pool:
        parts = [p for p in pool.map(_template_subject, pick) if p is not None]
    w = np.array([n for _, n in parts], float)
    tpl = np.sum([m * n for m, n in parts], axis=0) / w.sum()
    np.savez(TEMPLATE, template=tpl, subjects=np.array([f"{d}/{s}" for d, s in pick]), trials=int(w.sum()))
    return tpl


def markers(ds, sub):
    """All non-boundary event markers of the continuous file, 0-based samples on the 1 kHz grid."""
    sp, _ = ac.cont_paths(ds, sub)
    g = ac._eeglab(sp)
    fs = float(g("srate"))
    return np.array(sorted({int(round((float(e.latency) - 1) * 1000.0 / fs)) for e in np.atleast_1d(g("event"))
                            if str(e.type).strip().lower() != "boundary"}), np.int64)


def detector(cz_erp, tpl):
    """Matched-filter projection amplitude a[t0] and correlation r[t0] for the window [t0, t0+L)."""
    L = tpl.size
    t = tpl - tpl.mean()
    tn = np.sqrt((t ** 2).sum())
    x = cz_erp
    ones = np.ones(L)
    s1 = fftconvolve(x, ones[::-1], "valid")
    s2 = fftconvolve(x ** 2, ones[::-1], "valid")
    xt = fftconvolve(x, t[::-1], "valid")                       # sum x*(t - mean t)
    var = np.maximum(s2 - s1 ** 2 / L, 1e-12)
    r = xt / (np.sqrt(var) * tn)
    a = xt / tn ** 2                                            # least-squares template gain
    return a, r


def peaks(a, r, big, thr_min):
    """Candidate detections: local maxima of a (over +-REFRACTORY/2) with r >= R_MIN, no artifact,
    a >= thr_min. Returns (t0, a) sorted by time; thresholds are applied later."""
    from scipy.ndimage import maximum_filter1d
    m = maximum_filter1d(a, REFRACTORY + 1, mode="nearest")
    idx = np.flatnonzero((a == m) & (r >= R_MIN) & (a >= thr_min) & ~big)
    return idx, a[idx]


def chosen_D():
    g = json.load(open(os.path.join(cf.OUT_DIR, "causal_filter.json")))["gate1_causal_filter_dataset_macro_validation"]
    return int(next(k for k in g if "picked on training" in k).split("D=")[1].split(" ")[0])


def _subject(key):
    ds, sub = key
    import val_split as vs
    from scipy.ndimage import maximum_filter1d
    tpl = np.load(TEMPLATE)["template"]
    D = chosen_D()
    data, onset, epochs, labels_cls = vs.load_validation_subject(ds, sub)
    del data
    x24, labels, trig, rr_labels = ac.load_stream(ds, sub)
    eeg = [c for c in rr_labels if c in labels]
    out = ac.run_chain(x24, labels, eeg).astype(np.float64) / (1 << ac.OUT_LSB_EXP)   # uV, [3, T]
    del x24
    T = out.shape[1]
    mk = markers(ds, sub)
    true = [(k, trig[int(ep)] - 1) for k, ep in enumerate(np.asarray(epochs))
            if int(ep) in trig and 2000 <= trig[int(ep)] - 1 <= T - 3000]
    # padding check: the gate-1 approximation (epoch cut, odd-reflection pad, causal) on the same samples
    pad_wins = [out[:, t - 1000:t + 2000] for _, t in true]
    feats_pad = (cf.features(cf.filtered(np.stack(pad_wins, axis=2), "causal"), 1000 + D)
                 if pad_wins else np.zeros((0, 16)))
    # continuous causal bands: a running filter, as on the device (no epoch padding needed)
    F = {name: sosfilt(hc.butter_sos(lo, hi), out, axis=1) for name, lo, hi in hc.BANDS}
    del out
    cz = F["erp"][0] if DET in ("cz", "peruser") else F["erp"].mean(axis=0)
    start, minutes = 0, T / 60000.0
    if DET == "peruser":
        # the subject's own template from its first-half trials; detection scored on the second half only
        half = T // 2
        first = [t for _, t in true if t + TPL_LEN < half]
        if len(first) < 3:
            true, first = [], []
        else:
            tpl = np.mean([cz[t:t + TPL_LEN] - cz[t - 500:t].mean() for t in first], axis=0)
        start, minutes = half, (T - half) / 60000.0
        true = [(k, t) for k, t in true if t >= half]
        mk = mk[mk >= half - QUIET]
    a, r = detector(cz, tpl)
    big = maximum_filter1d(np.abs(cz), TPL_LEN, origin=-(TPL_LEN // 2), mode="nearest")[:a.size] > ARTIFACT_UV
    cand_t, cand_a = peaks(a, r, big, thr_min=0.0)
    keep = cand_t >= start
    cand_t, cand_a = cand_t[keep], cand_a[keep]

    def feats_at(onsets, shift):
        if not len(onsets):
            return np.zeros((0, 16))
        Fw = {n: np.stack([v[:, o - 1500:o + 1800] for o in onsets], axis=2) for n, v in F.items()}
        return cf.features(Fw, 1500 + shift)

    true_t = np.array([t for _, t in true], np.int64)
    # features only for candidates that could be hits (within the widest tolerance of a true onset)
    near = np.array([true_t.size > 0 and np.abs(true_t - t).min() <= max(TOLS) and 1500 <= t <= T - 1800
                     for t in cand_t], bool)
    return dict(key=f"{ds}/{sub}", dataset=ds, minutes=minutes, markers=mk, D=D,
                cand_t=cand_t, cand_a=cand_a, cand_r=r[cand_t],
                true_k=np.array([k for k, _ in true], int), true_t=true_t,
                label=np.asarray(labels_cls)[[k for k, _ in true]] if true else np.zeros(0, int),
                n_epochs=len(epochs),
                feats_true={0: feats_at(true_t, 0), D: feats_at(true_t, D)},
                feats_pad_all=feats_pad,
                cand_near=near, feats_cand={D: feats_at(cand_t[near], D)})


def run(args):
    os.makedirs(CACHE, exist_ok=True)
    if not os.path.exists(TEMPLATE):
        print("building template from training subjects ...", flush=True)
        build_template(args.workers)
    with open(os.path.join(ac.CONT, "subset.json")) as fh:
        keys = [tuple(k) for k in json.load(fh)]
    path = lambda k: os.path.join(CACHE, f"{k[0]}_{k[1]}.pkl")     # noqa: E731
    todo = [k for k in keys if not os.path.exists(path(k))]
    print(f"{len(keys) - len(todo)} cached, {len(todo)} to run", flush=True)
    t0 = time.time()
    with Pool(args.workers, maxtasksperchild=1) as pool:
        for i, p in enumerate(pool.imap_unordered(_subject, todo)):
            with open(path(p["key"].split("/")), "wb") as fh:
                pickle.dump(p, fh)
            print(f"  {i + 1}/{len(todo)} {p['key']} ({time.time() - t0:.0f}s)", flush=True)


def evaluate_subject(p, thr, tol):
    """Hits / misses / false alarms for one subject at one threshold."""
    sel = p["cand_a"] >= thr
    det = p["cand_t"][sel]
    mk = p["markers"]
    hit_idx = {}                             # true trial index -> detection index (closest)
    for j, t in enumerate(p["true_t"]):
        if det.size:
            k = int(np.argmin(np.abs(det - t)))
            if abs(int(det[k]) - int(t)) <= tol:
                hit_idx[j] = int(np.flatnonzero(sel)[k])
    near = np.zeros(det.size, bool)
    if mk.size and det.size:
        pos = np.searchsorted(mk, det)
        for i, t in enumerate(det):
            for q in (pos[i] - 1, pos[i]):
                if 0 <= q < mk.size and abs(int(mk[q]) - int(t)) <= QUIET:
                    near[i] = True
    return dict(hits=len(hit_idx), trials=int(p["true_t"].size), fa=int((~near).sum()),
                near_other=int(near.sum()) - len(hit_idx), minutes=p["minutes"], hit_idx=hit_idx)


def score(args):
    import winning_config as wc
    from reference_mismatch import hw_predict, refit
    with open(os.path.join(ac.CONT, "subset.json")) as fh:
        keys = [tuple(k) for k in json.load(fh)]
    P = []
    for k in keys:
        with open(os.path.join(CACHE, f"{k[0]}_{k[1]}.pkl"), "rb") as fh:
            P.append(pickle.load(fh))
    P = [p for p in P if p["true_t"].size]
    gate1 = json.load(open(os.path.join(cf.OUT_DIR, "causal_filter.json")))
    D = int(next(k for k in gate1["gate1_causal_filter_dataset_macro_validation"] if "picked on training" in k)
            .split("D=")[1].split(" ")[0])
    z = np.load(cf.FEATURES)
    tr = z["split"] == "train"
    Xd = z["f_ca"][cf.D_GRID_MS.index(D)]
    causal_model = refit(Xd[tr], z["label"][tr])
    model = hc.load_model()
    dep = (np.array(model["folded_form"]["W_eff"]), np.array(model["folded_form"]["b_eff"]),
           np.array([c["quantizer_low"] for c in model["columns"]]),
           np.array([c["quantizer_high"] for c in model["columns"]]))

    grid = np.quantile(np.concatenate([p["cand_a"] for p in P]), np.linspace(0, 0.9995, 400))
    res = {"subjects_with_located_trials": len(P), "located_trials": int(sum(p["true_t"].size for p in P)),
           "minutes": round(sum(p["minutes"] for p in P), 1), "template": {
               "length_ms": TPL_LEN, "subjects": N_TEMPLATE_SUBJECTS,
               "trials": int(np.load(TEMPLATE)["trials"])},
           "causal_model_D_ms": D, "gate3": {}, "gate4": {}}

    # false alarms per subject per threshold, precomputed (near-marker status is threshold-free)
    def near_marker(p):
        mk, det = p["markers"], p["cand_t"]
        if not mk.size:
            return np.zeros(det.size, bool)
        pos = np.searchsorted(mk, det)
        lo = np.abs(det - mk[np.clip(pos - 1, 0, mk.size - 1)])
        hi = np.abs(det - mk[np.clip(pos, 0, mk.size - 1)])
        return np.minimum(lo, hi) <= QUIET
    FA = np.array([[int(((p["cand_a"] >= t) & ~near_marker(p)).sum()) for t in grid] for p in P])
    MIN = np.array([p["minutes"] for p in P])

    def loso_threshold(i, target):
        m = np.ones(len(P), bool)
        m[i] = False
        rate = FA[m].sum(axis=0) / MIN[m].sum()
        ok = np.flatnonzero(rate <= target)
        return float(grid[ok[0]]) if ok.size else float(grid[-1])

    # ROC-style curve over all subjects (descriptive)
    curve = []
    for thr in grid[::20]:
        e = [evaluate_subject(p, thr, 50) for p in P]
        curve.append(dict(threshold_gain=round(float(thr), 3),
                          hit_rate_50ms=round(sum(x["hits"] for x in e) / sum(x["trials"] for x in e), 4),
                          fa_per_min=round(sum(x["fa"] for x in e) / sum(x["minutes"] for x in e), 3)))
    res["gate3"]["curve_all_subjects_tol50"] = curve

    for target in FA_TARGETS:
        for tol in TOLS:
            agg = dict(hits=0, trials=0, fa=0, near_other=0, minutes=0.0)
            rows = []
            y_det, c_det, c_true, c_dep, d_det = [], [], [], [], []
            for i, p in enumerate(P):
                thr = loso_threshold(i, target)
                e = evaluate_subject(p, thr, tol)
                for kk in ("hits", "trials", "fa", "near_other", "minutes"):
                    agg[kk] += e[kk]
                rows.append(dict(subject=p["key"], threshold_gain=round(thr, 3), hits=e["hits"], trials=e["trials"],
                                 fa_per_min=round(e["fa"] / e["minutes"], 3)))
                if tol == 50:
                    # gate 4: features at detected onset vs true onset (same causal model)
                    cand_ok_idx = np.flatnonzero(p["cand_near"])
                    for j, ci in e["hit_idx"].items():
                        pos = np.searchsorted(cand_ok_idx, ci)
                        if pos >= cand_ok_idx.size or cand_ok_idx[pos] != ci:
                            continue
                        y_det.append(p["label"][j])
                        d_det.append(p["dataset"])
                        c_det.append(p["feats_cand"][D][pos])
                        c_true.append(p["feats_true"][D][j])
                        c_dep.append(p["feats_true"][0][j])
            res["gate3"][f"fa_target_{target}_per_min_tol_{tol}ms"] = dict(
                hit_rate=round(agg["hits"] / agg["trials"], 4), hits=agg["hits"], trials=agg["trials"],
                fa_per_min=round(agg["fa"] / agg["minutes"], 3),
                detections_near_other_markers=agg["near_other"], per_subject=rows if tol == 50 else None)
            if tol == 50 and y_det:
                y, dd = np.array(y_det), np.array(d_det)
                pd_ = hw_predict(np.array(c_det), *causal_model)
                pt = hw_predict(np.array(c_true), *causal_model)
                res["gate4"][f"fa_target_{target}_per_min"] = dict(
                    trials_detected=int(y.size),
                    dataset_macro_causal_model_detected_onset=round(float(wc.dataset_macro(y, pd_, dd)[0]), 4),
                    dataset_macro_causal_model_true_onset=round(float(wc.dataset_macro(y, pt, dd)[0]), 4),
                    same_class_detected_vs_true=round(float((pd_ == pt).mean()), 4),
                    datasets=sorted(set(dd.tolist())))
    # all located trials, true onset: continuous causal stream vs shipped zero-phase (ARM cache)
    y = np.concatenate([p["label"] for p in P])
    dd = np.concatenate([[p["dataset"]] * p["true_t"].size for p in P])
    Xt = np.concatenate([p["feats_true"][D] for p in P])
    res["gate4"]["all_located_true_onset"] = dict(
        trials=int(y.size),
        dataset_macro_causal_model_continuous_stream=round(float(wc.dataset_macro(y, hw_predict(Xt, *causal_model), dd)[0]), 4),
        dataset_macro_shipped_model_on_causal_stream_no_shift=round(float(wc.dataset_macro(
            y, hw_predict(np.concatenate([p["feats_true"][0] for p in P]), *dep), dd)[0]), 4))
    print(json.dumps({k: v for k, v in res.items() if k != "gate3"}, indent=2))
    for k, v in res["gate3"].items():
        if k.startswith("fa_target"):
            print(f"  {k}: hit {v['hit_rate']:.3f} ({v['hits']}/{v['trials']}), FA {v['fa_per_min']}/min, "
                  f"near other markers {v['detections_near_other_markers']}")
    res["detector_input"] = DET
    with open(os.path.join(OUT_DIR, f"self_trigger{SUFFIX}.json"), "w") as fh:
        json.dump(res, fh, indent=2)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--workers", type=int, default=2)
    sp.add_parser("score")
    a = ap.parse_args()
    {"run": run, "score": score}[a.cmd](a)


if __name__ == "__main__":
    main()
