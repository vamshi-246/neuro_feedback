#!/usr/bin/env python3
"""Multi-event integration: decide on the last N stimuli instead of one.

Validation subjects of the locked split. For each trial, the causal window = that trial and the N-1
before it in recording order (same subject). The device averages its hardware-path logits over the
window (for a linear head this equals averaging the 8-bit codes) and takes argmax. Target = the window's
mean rating, binned with the same cut points (Low < 4 <= Moderate < 7 <= High); severe = mean >= 7.
    three-class   shipped model (deployed weights, untouched)
    severe        linear 16 -> 2 head + 8-bit bounds fitted on training subjects (same recipe as the
                  shipped head), hardware path

Controls (the averaged window converges on the person's overall level, which is where the model's
information is; these separate "tracks pain" from "estimates who is in more pain"):
    level-only    every window of a subject gets the subject's mean logit over ALL its trials
                  (non-causal, uses the whole session: an upper bound for pure level estimation)
    shuffled      trials shuffled within subject before windowing (3 shuffles): does adjacency matter?
    tracking r    window mean predicted score (logit High - logit Low) vs window mean rating, both
                  centred per subject, pooled Pearson r: does the device follow changes within a person?
Statistics: windows overlap, so intervals are subject-level bootstrap (resample validation subjects within
each dataset, 400 reps). Reported per N: windows, class counts, number of datasets dataset_macro averages.
Latency: inter-stimulus interval per dataset measured from the located onsets in the raw continuous
recordings (outputs/self_trigger/cache), consecutive epochs only.

    .venv/bin/python scripts/analysis/multi_event.py
"""
import json
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "scripts", "hardware"))
sys.path.insert(0, os.path.join(REPO, "scripts", "preprocessing"))
import trial_table as tt  # noqa: E402

OUT = os.path.join(REPO, "outputs", "multi_event")
NS = [1, 2, 3, 5, 10, 20]
BOOT = 400


def bin3(r):
    return np.where(r < 4, 0, np.where(r < 7, 1, 2))


def severe_head(z):
    from export_deployment import fit_head, fold_standardization
    from rich_feature_extraction import fit_uint8_bounds
    tr = z["split"] == "train"
    mean, sd, W, b = fit_head(z["X"][tr], z["severe"][tr], 2)
    W_eff, b_eff = fold_standardization(mean, sd, W, b)
    lo, hi = fit_uint8_bounds(z["X"][tr])
    return W_eff, b_eff, lo, hi


def windows(order_by_subject, L, rating, N):
    """Causal window means. Returns per-window (subject id, mean logits, mean rating, last index)."""
    sid, ml, mr, last = [], [], [], []
    for s, idx in enumerate(order_by_subject):
        if len(idx) < N:
            continue
        cl = np.cumsum(np.vstack([np.zeros((1, L.shape[1])), L[idx]]), axis=0)
        cr = np.concatenate([[0.0], np.cumsum(rating[idx])])
        for j in range(N - 1, len(idx)):
            ml.append((cl[j + 1] - cl[j + 1 - N]) / N)
            mr.append((cr[j + 1] - cr[j + 1 - N]) / N)
            sid.append(s)
            last.append(idx[j])
    return np.array(sid), np.array(ml), np.array(mr), np.array(last)


def macro(y, p, ds):
    import winning_config as wc
    return wc.dataset_macro(y, p, ds)


def strat_pick(subj_ds, rng):
    """Subject resample stratified by dataset (dataset_macro averages per dataset, so each keeps its count)."""
    subj_ds = np.asarray(subj_ds)
    return np.concatenate([rng.choice(np.flatnonzero(subj_ds == d), (subj_ds == d).sum())
                           for d in sorted(set(subj_ds.tolist()))])


def boot_ci(sid, y, p, ds, n_subj, rng):
    by = [np.flatnonzero(sid == s) for s in range(n_subj)]
    subj_ds = [ds[b[0]] if b.size else "" for b in by]
    vals = []
    for _ in range(BOOT):
        pick = strat_pick(subj_ds, rng)
        rows = np.concatenate([by[s] for s in pick])
        if rows.size:
            vals.append(macro(y[rows], p[rows], ds[rows])[0])
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]


def tracking_r(sid, score, mr):
    sc, rc = score.copy(), mr.copy()
    for s in np.unique(sid):
        m = sid == s
        sc[m] -= sc[m].mean()
        rc[m] -= rc[m].mean()
    keep = np.abs(rc) > 0
    return round(float(np.corrcoef(sc[keep], rc[keep])[0, 1]), 4) if keep.sum() > 2 else None


def isi_per_dataset():
    out = {}
    cache = os.path.join(REPO, "outputs", "self_trigger", "cache")
    for f in sorted(os.listdir(cache)) if os.path.isdir(cache) else []:
        p = pickle.load(open(os.path.join(cache, f), "rb"))
        k, t = p["true_k"], p["true_t"]
        d = [t[i + 1] - t[i] for i in range(len(k) - 1) if k[i + 1] == k[i] + 1]
        out.setdefault(p["dataset"], []).extend(d)
    return {ds: dict(median_s=round(float(np.median(v)) / 1000, 2), p10_s=round(float(np.percentile(v, 10)) / 1000, 2),
                     p90_s=round(float(np.percentile(v, 90)) / 1000, 2), pairs=len(v))
            for ds, v in out.items() if v}


def analyse(z, task, L, rng):
    va = np.flatnonzero(z["split"] == "val")
    subjects = sorted(set(zip(z["dataset"][va], z["subject"][va])))
    order = []
    for d, s in subjects:
        rows = va[(z["dataset"][va] == d) & (z["subject"][va] == s)]
        order.append(rows[np.argsort(z["epoch"][rows])])
    ds_of = np.array([d for d, _ in subjects])
    rating = z["rating"]
    label_fn = bin3 if task == "three_class" else (lambda r: (r >= 7).astype(int))
    hi_lo = (L[:, -1] - L[:, 0])
    level = {s: L[idx].mean(axis=0) for s, idx in enumerate(order)}
    res = {}
    for N in NS:
        sid, ml, mr, last = windows(order, L, rating, N)
        y = label_fn(mr)
        p = np.argmax(ml, axis=1)
        ds = ds_of[sid]
        acc, nds = macro(y, p, ds)
        p_level = np.array([np.argmax(level[s]) for s in sid])
        sh = []
        for k in range(3):
            r2 = np.random.default_rng(100 + k)
            order_sh = [r2.permutation(o) for o in order]
            s2, m2, r2_, _ = windows(order_sh, L, rating, N)
            sh.append(macro(label_fn(r2_), np.argmax(m2, axis=1), ds_of[s2])[0])
        _, mscore, _, _ = windows(order, hi_lo[:, None], rating, N)
        res[str(N)] = dict(
            windows=int(y.size), class_counts=np.bincount(y, minlength=3 if task == "three_class" else 2).tolist(),
            datasets_averaged=nds, dataset_macro=round(acc, 4),
            ci95_subject_bootstrap=boot_ci(sid, y, p, ds, len(order), rng),
            level_only_control=round(macro(y, p_level, ds)[0], 4),
            shuffled_order_control=round(float(np.mean(sh)), 4),
            tracking_r_within_subject=tracking_r(sid, mscore[:, 0], mr))
        print(f"  {task} N={N:>2}: {acc:.4f} {res[str(N)]['ci95_subject_bootstrap']}  level-only "
              f"{res[str(N)]['level_only_control']:.4f}  shuffled {res[str(N)]['shuffled_order_control']:.4f}  "
              f"track r {res[str(N)]['tracking_r_within_subject']}  windows {y.size} {res[str(N)]['class_counts']}",
              flush=True)
    return res


# ------------------------------------------------------------------ device scenarios that should help

CAL_TRIALS = 20


def calibrate_bias(L, y, n_classes, steps=300, lr=0.5):
    """Per-user bias only (n_classes numbers): minimise class-balanced cross-entropy of softmax(L + b)."""
    b = np.zeros(n_classes)
    cnt = np.bincount(y, minlength=n_classes).astype(float)
    w = np.where(cnt > 0, len(y) / (n_classes * np.maximum(cnt, 1)), 0.0)[y]
    for _ in range(steps):
        z = L + b
        z -= z.max(axis=1, keepdims=True)
        pr = np.exp(z)
        pr /= pr.sum(axis=1, keepdims=True)
        g = pr.copy()
        g[np.arange(len(y)), y] -= 1
        b -= lr * (w[:, None] * g).sum(axis=0) / w.sum()
    return b


def event_types(z):
    r = np.load(os.path.join(REPO, "outputs", "rich_full", "rich_all9_features.npz"), allow_pickle=True)
    key = {(d, s, int(e)): i for i, (d, s, e) in enumerate(zip(r["dataset_id"], r["subject_id"], r["epoch_index"]))}
    idx = np.array([key.get((d, s, int(e)), key.get((d, s, int(e) - 1), -1))
                    for d, s, e in zip(z["dataset"], z["subject"], z["epoch"])])
    assert (idx >= 0).all() and (r["labels"][idx] == z["label"]).all()
    return np.array([str(x) for x in r["event_type"][idx]])


def scenarios(z, task, L, rng):
    """(a) bias-only calibration on each subject's first CAL_TRIALS trials, scored on the rest (N windows
    inside the rest only); (b) repeated identical stimulus: windows of N consecutive trials with the same
    event code (USES STIMULUS-CONDITION KNOWLEDGE: the device would have to repeat one fixed probe)."""
    va = np.flatnonzero(z["split"] == "val")
    subjects = sorted(set(zip(z["dataset"][va], z["subject"][va])))
    label_fn = bin3 if task == "three_class" else (lambda r: (r >= 7).astype(int))
    K = L.shape[1]
    ev = event_types(z)
    rating = z["rating"]
    out = {"calibration": {}, "same_stimulus": {}}
    order, ds_of, Lcal = [], [], L.copy()
    for d, s in subjects:
        rows = va[(z["dataset"][va] == d) & (z["subject"][va] == s)]
        rows = rows[np.argsort(z["epoch"][rows])]
        if len(rows) <= CAL_TRIALS + 5:
            continue
        cal, rest = rows[:CAL_TRIALS], rows[CAL_TRIALS:]
        Lcal[rest] = L[rest] + calibrate_bias(L[cal], label_fn(rating[cal]), K)
        order.append(rest)
        ds_of.append(d)
    ds_of = np.array(ds_of)
    for N in NS:
        r_ = {}
        for name, LL in (("uncalibrated", L), ("bias_calibrated", Lcal)):
            sid, ml, mr, _ = windows(order, LL, rating, N)
            y = label_fn(mr)
            p = np.argmax(ml, axis=1)
            r_[name] = round(macro(y, p, ds_of[sid])[0], 4)
            if name == "bias_calibrated":
                r_["ci95_subject_bootstrap"] = boot_ci(sid, y, p, ds_of[sid], len(order), rng)
                r_["windows"] = int(y.size)
        out["calibration"][str(N)] = r_
    # same stimulus: per subject and event code, consecutive (in recording order) trials of that code
    groups, gds = [], []
    for d, s in subjects:
        rows = va[(z["dataset"][va] == d) & (z["subject"][va] == s)]
        rows = rows[np.argsort(z["epoch"][rows])]
        for e in sorted(set(ev[rows])):
            g = rows[ev[rows] == e]
            if len(g) >= 2:
                groups.append(g)
                gds.append(d)
    gds = np.array(gds)
    for N in NS:
        sid, ml, mr, _ = windows(groups, L, rating, N)
        if not sid.size:
            continue
        y = label_fn(mr)
        p = np.argmax(ml, axis=1)
        acc, nds = macro(y, p, gds[sid])
        out["same_stimulus"][str(N)] = dict(dataset_macro=round(acc, 4), windows=int(y.size), datasets_averaged=nds,
                                            tracking_r_within_subject_condition=tracking_r(sid, (ml[:, -1] - ml[:, 0]), mr))
    # calibration (first CAL_TRIALS trials, any stimulus) + same-stimulus windows inside the remaining trials
    cg, cgd = [], []
    for rest, d in zip(order, ds_of):
        for e in sorted(set(ev[rest])):
            g = rest[ev[rest] == e]
            if len(g) >= 2:
                cg.append(g)
                cgd.append(d)
    cgd = np.array(cgd)
    out["calibration_plus_same_stimulus"] = {}
    for N in NS:
        r_ = {}
        for name, LL in (("uncalibrated", L), ("bias_calibrated", Lcal)):
            sid, ml, mr, _ = windows(cg, LL, rating, N)
            if not sid.size:
                continue
            y = label_fn(mr)
            p = np.argmax(ml, axis=1)
            acc, nds = macro(y, p, cgd[sid])
            r_[name] = round(acc, 4)
            if name == "bias_calibrated":
                r_.update(ci95_subject_bootstrap=boot_ci(np.array([0] * 0) if False else sid, y, p, cgd[sid],
                                                         len(cg), rng),
                          windows=int(y.size), datasets_averaged=nds)
        if r_:
            out["calibration_plus_same_stimulus"][str(N)] = r_
    out["calibration_trials"] = CAL_TRIALS
    out["subjects_calibrated"] = len(order)
    out["same_stimulus_groups"] = len(groups)
    for k in ("calibration", "same_stimulus", "calibration_plus_same_stimulus"):
        for N, v in out[k].items():
            print(f"  {task} {k} N={N}: {v}", flush=True)
    return out


def rich_column(z, name):
    r = np.load(os.path.join(REPO, "outputs", "rich_full", "rich_all9_features.npz"), allow_pickle=True)
    key = {(d, s, int(e)): i for i, (d, s, e) in enumerate(zip(r["dataset_id"], r["subject_id"], r["epoch_index"]))}
    idx = np.array([key.get((d, s, int(e)), key.get((d, s, int(e) - 1), -1))
                    for d, s, e in zip(z["dataset"], z["subject"], z["epoch"])])
    assert (idx >= 0).all() and (r["labels"][idx] == z["label"]).all()
    return r[name][idx].astype(np.float64)


def float_head_logits(Xtr, ytr, X, K):
    from export_deployment import fit_head, fold_standardization
    mean, sd, W, b = fit_head(Xtr, ytr, K)
    W_eff, b_eff = fold_standardization(mean, sd, W, b)
    return X @ W_eff.T + b_eff


def calibration_controls(z, task, L_eeg, rng):
    """What does the EEG add under calibration? Same trials for every arm (subjects with > 25 trials, first
    20 for calibration, the rest scored; single trial). Arms, each uncalibrated and bias-calibrated:
        eeg          the device head (hardware path)
        labels_only  zero logits: calibration alone = a per-subject constant class from the first 20 ratings
        laser        1-feature linear head on the stimulator setting (float), fitted on training subjects
        eeg_laser    17-feature linear head (16 EEG + laser, float), fitted on training subjects
    Paired subject bootstrap (same resamples for both sides) for calibrated - uncalibrated and eeg vs laser."""
    label_fn = bin3 if task == "three_class" else (lambda r: (r >= 7).astype(int))
    K = 3 if task == "three_class" else 2
    tr = z["split"] == "train"
    yall = z["label"] if task == "three_class" else z["severe"]
    lp = rich_column(z, "laser_power")[:, None]
    arms = {"eeg": L_eeg, "labels_only": np.zeros_like(L_eeg),
            "laser": float_head_logits(lp[tr], yall[tr], lp, K),
            "eeg_laser": float_head_logits(np.hstack([z["X"], lp])[tr], yall[tr], np.hstack([z["X"], lp]), K)}
    va = np.flatnonzero(z["split"] == "val")
    subjects = sorted(set(zip(z["dataset"][va], z["subject"][va])))
    rest_rows, rest_sid, cal_sets = [], [], []
    for d, s in subjects:
        rows = va[(z["dataset"][va] == d) & (z["subject"][va] == s)]
        rows = rows[np.argsort(z["epoch"][rows])]
        if len(rows) <= CAL_TRIALS + 5:
            continue
        cal_sets.append((rows[:CAL_TRIALS], rows[CAL_TRIALS:]))
    rows_all = np.concatenate([r for _, r in cal_sets])
    sid = np.concatenate([[i] * len(r) for i, (_, r) in enumerate(cal_sets)])
    y = label_fn(z["rating"][rows_all])
    ds = z["dataset"][rows_all]
    preds = {}
    for name, L in arms.items():
        Lc = L.copy()
        for cal, rest in cal_sets:
            Lc[rest] = L[rest] + calibrate_bias(L[cal], label_fn(z["rating"][cal]), K)
        preds[name] = np.argmax(L[rows_all], 1)
        preds[name + "+cal"] = np.argmax(Lc[rows_all], 1)
    by = [np.flatnonzero(sid == i) for i in range(len(cal_sets))]
    point = {k: round(macro(y, p, ds)[0], 4) for k, p in preds.items()}
    pairs = [("eeg+cal", "eeg"), ("labels_only+cal", "labels_only"), ("laser+cal", "laser"),
             ("eeg_laser+cal", "eeg_laser"), ("eeg+cal", "labels_only+cal"), ("eeg+cal", "laser+cal"),
             ("eeg_laser+cal", "laser+cal"), ("eeg", "laser")]
    diffs = {f"{a} - {b}": [] for a, b in pairs}
    for _ in range(BOOT):
        pick = strat_pick([ds[b[0]] for b in by], rng)
        rr = np.concatenate([by[i] for i in pick])
        m = {k: macro(y[rr], p[rr], ds[rr])[0] for k, p in preds.items()}
        for a, b in pairs:
            diffs[f"{a} - {b}"].append(m[a] - m[b])
    out = dict(subjects=len(cal_sets), trials_scored=int(rows_all.size), dataset_macro=point,
               paired_diff_ci95={k: [round(float(np.mean(v)), 4), round(float(np.percentile(v, 2.5)), 4),
                                     round(float(np.percentile(v, 97.5)), 4)] for k, v in diffs.items()},
               note="paired_diff: [mean, 2.5%, 97.5%]; eeg arm on the hardware path, laser arms float")
    print(f"  {task} controls: {point}")
    for k, v in out["paired_diff_ci95"].items():
        print(f"     {k}: {v}")
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    z = tt.load()
    rng = np.random.default_rng(20261121)
    res = {"validation_subjects": 136, "window": "causal: current trial + N-1 previous (recording order)",
           "isi_per_dataset_from_raw_recordings": isi_per_dataset()}
    res["three_class_shipped_model"] = analyse(z, "three_class", tt.logits(z["X"], *tt.deployed()), rng)
    res["severe_linear_head"] = analyse(z, "severe", tt.logits(z["X"], *severe_head(z)), rng)
    res["scenarios_three_class"] = scenarios(z, "three_class", tt.logits(z["X"], *tt.deployed()), rng)
    res["scenarios_severe"] = scenarios(z, "severe", tt.logits(z["X"], *severe_head(z)), rng)
    res["calibration_controls_three_class"] = calibration_controls(z, "three_class", tt.logits(z["X"], *tt.deployed()), rng)
    res["calibration_controls_severe"] = calibration_controls(z, "severe", tt.logits(z["X"], *severe_head(z)), rng)
    with open(os.path.join(OUT, "multi_event.json"), "w") as fh:
        json.dump(res, fh, indent=2)
    print(json.dumps(res["isi_per_dataset_from_raw_recordings"], indent=1))


if __name__ == "__main__":
    main()
