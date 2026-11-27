#!/usr/bin/env python3
"""Self-triggering with a learned "stimulus here / not here" detector (the user's "no-pain class" idea).

The device would run its 16-feature pipeline on overlapping windows every HOP ms. A detector trained on
those same features (plus, in a second variant, the gate-3 matched-filter gain and correlation) says
whether the window's onset mark sits on a real stimulus. Detections then get the three-class grade from
the gate-1 causal model at the detected onset. Same data, ground truth, false-alarm definition and
leave-one-subject-out threshold rule as gate 3 (scripts/live/self_trigger.py), so the numbers compare
directly with the matched filter.

    windows    every HOP = 50 ms of the ARM-chain output (raw recording -> causal), continuous running
               filters; 16 features with the gate-1 windows shifted by D (120 ms, picked on training)
    positive   onset within POS_TOL = 25 ms of a located rated trial (the nearest grid point)
    negative   onset >= 50 ms from every located trial AND either within 1.5 s of one (misaligned:
               the hard case for sliding windows) or more than 1.5 s from every marker (quiet EEG).
               Windows near unrated / other markers are left out of training.
    detector   gradient boosting, trained leave-one-subject-out over the 24 recordings (the scored
               person is never in the detector's training set; none of them was in the classifier's)
    detection  local maximum of the detector probability over +-750 ms, no 100 uV artifact; threshold
               leave-one-subject-out for a false-alarm target, exactly as in gate 3

    .venv/bin/python scripts/live/learned_trigger.py extract     # ~1 h, needs data_cache/continuous/
    .venv/bin/python scripts/live/learned_trigger.py score
"""
import argparse
import json
import os
import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy.signal import sosfilt

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [HERE, os.path.join(REPO, "scripts", "hardware"), os.path.join(REPO, "scripts", "preprocessing")]
import arm_chain as ac          # noqa: E402
import causal_filter as cf      # noqa: E402
import hw_common as hc          # noqa: E402
import self_trigger as st       # noqa: E402

OUT_DIR = os.path.join(REPO, "outputs", "learned_trigger")
CACHE = os.path.join(OUT_DIR, "cache")
HOP = 50
POS_TOL = 25
CHUNK = 400
PRE, POST = 1500, 1800


def _subject(key):
    ds, sub = key
    import val_split as vs
    from scipy.ndimage import maximum_filter1d
    tpl = np.load(os.path.join(st.OUT_DIR, "template.npz"))["template"]
    D = st.chosen_D()
    data, onset, epochs, labels_cls = vs.load_validation_subject(ds, sub)
    del data
    x24, labels, trig, rr_labels = ac.load_stream(ds, sub)
    eeg = [c for c in rr_labels if c in labels]
    out = ac.run_chain(x24, labels, eeg).astype(np.float64) / (1 << ac.OUT_LSB_EXP)
    del x24
    T = out.shape[1]
    true = [(k, trig[int(ep)] - 1) for k, ep in enumerate(np.asarray(epochs))
            if int(ep) in trig and 2000 <= trig[int(ep)] - 1 <= T - 3000]
    F = {name: sosfilt(hc.butter_sos(lo, hi), out, axis=1) for name, lo, hi in hc.BANDS}
    del out
    cz = F["erp"][0]
    a, r = st.detector(cz, tpl)
    big = maximum_filter1d(np.abs(cz), st.TPL_LEN, origin=-(st.TPL_LEN // 2), mode="nearest")[:a.size] > st.ARTIFACT_UV
    grid = np.arange(PRE, min(T - POST, a.size), HOP)
    feats = np.empty((grid.size, 16), np.float32)
    for i in range(0, grid.size, CHUNK):
        g = grid[i:i + CHUNK]
        Fw = {n: np.stack([v[:, o - PRE:o + POST] for o in g], axis=2) for n, v in F.items()}
        feats[i:i + g.size] = cf.features(Fw, PRE + D)
    true_t = np.array([t for _, t in true], np.int64)
    Fw = {n: np.stack([v[:, o - PRE:o + POST] for o in true_t], axis=2) for n, v in F.items()} if true_t.size else None
    return dict(key=f"{ds}/{sub}", dataset=ds, minutes=T / 60000.0, markers=st.markers(ds, sub), D=D,
                grid=grid, feats=feats, mf_a=a[grid].astype(np.float32), mf_r=r[grid].astype(np.float32),
                big=big[grid], true_t=true_t,
                label=np.asarray(labels_cls)[[k for k, _ in true]] if true else np.zeros(0, int),
                feats_true=cf.features(Fw, PRE + D) if Fw is not None else np.zeros((0, 16)))


def extract(args):
    os.makedirs(CACHE, exist_ok=True)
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
            print(f"  {i + 1}/{len(todo)} {p['key']} {p['grid'].size} windows, {p['true_t'].size} trials "
                  f"({time.time() - t0:.0f}s)", flush=True)


def window_labels(p):
    """1 positive, 0 negative, -1 left out (ambiguous or near an unrated/other marker)."""
    g, tt, mk = p["grid"], p["true_t"], p["markers"]
    d_true = np.full(g.size, 10 ** 9) if not tt.size else np.abs(g[:, None] - tt[None, :]).min(axis=1)
    d_mk = np.full(g.size, 10 ** 9) if not mk.size else np.abs(g[:, None] - mk[None, :]).min(axis=1)
    y = np.full(g.size, -1, np.int8)
    y[d_true <= POS_TOL] = 1
    y[(d_true >= 2 * POS_TOL) & (d_true <= st.QUIET)] = 0          # misaligned, near a rated trial
    y[(d_true > st.QUIET) & (d_mk > st.QUIET)] = 0                  # quiet EEG
    return y, d_true


def X_of(p, variant):
    if variant == "features16":
        return p["feats"]
    return np.column_stack([p["feats"], p["mf_a"], p["mf_r"]])


def score(args):
    from scipy.ndimage import maximum_filter1d
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    import winning_config as wc
    from reference_mismatch import hw_predict, refit
    keys = [tuple(k) for k in json.load(open(os.path.join(ac.CONT, "subset.json")))]
    P = []
    for k in keys:
        with open(os.path.join(CACHE, f"{k[0]}_{k[1]}.pkl"), "rb") as fh:
            p = pickle.load(fh)
        if p["true_t"].size:
            P.append(p)
    Y = [window_labels(p) for p in P]
    D = P[0]["D"]
    z = np.load(cf.FEATURES)
    tr = z["split"] == "train"
    causal_model = refit(z["f_ca"][cf.D_GRID_MS.index(D)][tr], z["label"][tr])
    res = dict(subjects=len(P), located_trials=int(sum(p["true_t"].size for p in P)),
               minutes=round(sum(p["minutes"] for p in P), 1), hop_ms=HOP, positive_tol_ms=POS_TOL,
               windows=int(sum(p["grid"].size for p in P)), causal_model_D_ms=D, variants={})
    mf = json.load(open(os.path.join(st.OUT_DIR, "self_trigger.json")))["gate3"]
    res["matched_filter_reference_tol50"] = {t: mf[f"fa_target_{t}_per_min_tol_50ms"]["hit_rate"] for t in st.FA_TARGETS}

    for variant in ("features16", "features16+matched_filter"):
        prob = []
        aucs, aucs_mis = [], []
        for i, p in enumerate(P):
            Xtr = np.concatenate([X_of(q, variant)[Y[j][0] >= 0] for j, q in enumerate(P) if j != i])
            ytr = np.concatenate([Y[j][0][Y[j][0] >= 0] for j in range(len(P)) if j != i])
            w = np.where(ytr == 1, (ytr == 0).sum() / max((ytr == 1).sum(), 1), 1.0)
            clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                                 l2_regularization=1.0, random_state=0)
            clf.fit(Xtr, ytr, sample_weight=w)
            pr = clf.predict_proba(X_of(p, variant))[:, 1]
            prob.append(pr)
            y, d = Y[i]
            m = y >= 0
            if (y[m] == 1).any() and (y[m] == 0).any():
                aucs.append(roc_auc_score(y[m], pr[m]))
            mm = (y == 1) | ((y == 0) & (d <= st.QUIET))
            if (y[mm] == 1).any() and (y[mm] == 0).any():
                aucs_mis.append(roc_auc_score(y[mm], pr[mm]))
            print(f"  {variant} {i + 1}/{len(P)} {p['key']} AUC {aucs[-1]:.3f}", flush=True)
        # candidates: local maxima over +-750 ms of the probability, no artifact
        Q = []
        span = st.REFRACTORY // HOP + 1
        for p, pr in zip(P, prob):
            mx = maximum_filter1d(pr, span, mode="nearest")
            idx = np.flatnonzero((pr == mx) & ~p["big"])
            Q.append(dict(key=p["key"], dataset=p["dataset"], minutes=p["minutes"], markers=p["markers"],
                          true_t=p["true_t"], label=p["label"], cand_t=p["grid"][idx], cand_a=pr[idx],
                          feats_cand=p["feats"][idx], feats_true=p["feats_true"]))
        grid = np.quantile(np.concatenate([q["cand_a"] for q in Q]), np.linspace(0, 0.99995, 600))

        def near_marker(q):
            mk, det = q["markers"], q["cand_t"]
            if not mk.size or not det.size:
                return np.zeros(det.size, bool)
            pos = np.searchsorted(mk, det)
            lo = np.abs(det - mk[np.clip(pos - 1, 0, mk.size - 1)])
            hi = np.abs(det - mk[np.clip(pos, 0, mk.size - 1)])
            return np.minimum(lo, hi) <= st.QUIET
        NM = [near_marker(q) for q in Q]
        FA = np.array([[int(((q["cand_a"] >= t) & ~nm).sum()) for t in grid] for q, nm in zip(Q, NM)])
        MIN = np.array([q["minutes"] for q in Q])

        def loso_threshold(i, target):
            m = np.ones(len(Q), bool)
            m[i] = False
            ok = np.flatnonzero(FA[m].sum(axis=0) / MIN[m].sum() <= target)
            return float(grid[ok[0]]) if ok.size else float(grid[-1])

        # threshold-free bound: the strongest candidate within 1.5 s of each trial, how close is it?
        off = []
        for q in Q:
            for t in q["true_t"]:
                near = np.abs(q["cand_t"] - t) <= st.QUIET
                if near.any():
                    j = np.flatnonzero(near)[np.argmax(q["cand_a"][near])]
                    off.append(int(q["cand_t"][j] - t))
        off = np.array(off)
        out = dict(window_auc_median=round(float(np.median(aucs)), 4),
                   window_auc_misaligned_only_median=round(float(np.median(aucs_mis)), 4),
                   strongest_near_trial_within_50ms=round(float((np.abs(off) <= 50).mean()), 4),
                   strongest_near_trial_within_100ms=round(float((np.abs(off) <= 100).mean()), 4),
                   gate3={}, gate4={}, end_to_end={})
        for target in st.FA_TARGETS:
            for tol in st.TOLS:
                agg = dict(hits=0, trials=0, fa=0, near_other=0, minutes=0.0)
                y_det, d_det, c_det, c_true = [], [], [], []
                for i, q in enumerate(Q):
                    thr = loso_threshold(i, target)
                    e = st.evaluate_subject(q, thr, tol)
                    for kk in agg:
                        agg[kk] += e[kk]
                    if tol == 50:
                        for j, ci in e["hit_idx"].items():
                            y_det.append(q["label"][j])
                            d_det.append(q["dataset"])
                            c_det.append(q["feats_cand"][ci])
                            c_true.append(q["feats_true"][j])
                out["gate3"][f"fa_target_{target}_per_min_tol_{tol}ms"] = dict(
                    hit_rate=round(agg["hits"] / agg["trials"], 4), hits=agg["hits"], trials=agg["trials"],
                    fa_per_min=round(agg["fa"] / agg["minutes"], 3), detections_near_other_markers=agg["near_other"])
                if tol == 50 and y_det:
                    y, dd = np.array(y_det), np.array(d_det)
                    pdet = hw_predict(np.array(c_det), *causal_model)
                    ptru = hw_predict(np.array(c_true), *causal_model)
                    out["gate4"][f"fa_target_{target}_per_min"] = dict(
                        trials_detected=int(y.size),
                        same_class_detected_vs_true=round(float((pdet == ptru).mean()), 4),
                        dataset_macro_detected_onset=round(float(wc.dataset_macro(y, pdet, dd)[0]), 4),
                        dataset_macro_true_onset=round(float(wc.dataset_macro(y, ptru, dd)[0]), 4))
                    n = agg["trials"]
                    out["end_to_end"][f"fa_target_{target}_per_min"] = dict(
                        stimuli=n, missed=round(1 - y.size / n, 4),
                        detected_right_grade=round(float((pdet == y).sum()) / n, 4),
                        detected_wrong_grade=round(float((pdet != y).sum()) / n, 4))
        res["variants"][variant] = out
        print(variant, json.dumps({k: v for k, v in out.items() if k != "gate3"}, indent=1), flush=True)
        for k, v in out["gate3"].items():
            if k.endswith("tol_50ms"):
                print(f"   {k}: hit {v['hit_rate']:.3f}, FA {v['fa_per_min']}/min", flush=True)
    with open(os.path.join(OUT_DIR, "learned_trigger.json"), "w") as fh:
        json.dump(res, fh, indent=2)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    e = sp.add_parser("extract")
    e.add_argument("--workers", type=int, default=3)
    sp.add_parser("score")
    a = ap.parse_args()
    {"extract": extract, "score": score}[a.cmd](a)


if __name__ == "__main__":
    main()
