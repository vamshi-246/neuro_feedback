#!/usr/bin/env python3
"""Would more data help? Validation accuracy against the number of training subjects.

Locked split; validation set fixed (136 subjects, 5,722 trials); training subjects subsampled as whole
subjects, stratified by dataset (each dataset keeps the same fraction, at least 1 subject), several
seeds per fraction. Dataset-macro balanced accuracy, 3 classes. Models:
    linear16   the device: 16 deployed features, linear head + 8-bit bounds refit on the subsample,
               scored on the hardware path. The 16 columns were selected using all training subjects,
               so small-fraction points are slightly optimistic.
    gbm16      tuned gradient boosting (winning_config.TUNED) on the same 16 features
    gbm194     tuned gradient boosting on the 194 rich features (Fz, Cz, C3, C4): the capacity check
Decision rule: slope of mean accuracy against log2(training subjects) = points gained per doubling.

Leave-one-dataset-out: train on the training subjects of k other datasets (random draws), score the
held-out dataset's validation subjects; tells whether more DIVERSE data helps.

    .venv/bin/python scripts/analysis/learning_curve.py      # ~20-30 min on 5 cores
"""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "scripts", "hardware"))
sys.path.insert(0, os.path.join(REPO, "scripts", "preprocessing"))
import trial_table as tt  # noqa: E402

OUT = os.path.join(REPO, "outputs", "learning_curve")
RICH = os.path.join(REPO, "outputs", "rich_full", "rich_all9_features.npz")
FRACTIONS = [0.1, 0.25, 0.5, 0.75, 1.0]
SEEDS = 6
LODO_K = [1, 2, 4, 8]
LODO_SEEDS = 3

_D = {}


def data():
    if not _D:
        t = tt.load()
        r = np.load(RICH, allow_pickle=True)
        key = {(d, s, int(e)): i for i, (d, s, e) in
               enumerate(zip(r["dataset_id"], r["subject_id"], r["epoch_index"]))}
        # rich rows aligned to the trial table (same admitted trials); epoch_index base checked below
        idx = np.array([key.get((d, s, int(e)), key.get((d, s, int(e) - 1), -1))
                        for d, s, e in zip(t["dataset"], t["subject"], t["epoch"])])
        assert (idx >= 0).all(), f"{(idx < 0).sum()} trials not in the rich archive"
        assert (r["labels"][idx] == t["label"]).all()
        t["R"] = r["features"][idx].astype(np.float64)
        _D.update(t)
    return _D


def fit_predict(model, rows_tr, rows_te):
    import winning_config as wc
    from reference_mismatch import hw_predict, refit
    z = data()
    y = z["label"]
    if model == "linear16":
        return hw_predict(z["X"][rows_te], *refit(z["X"][rows_tr], y[rows_tr]))
    X = z["X"] if model == "gbm16" else z["R"]
    m = wc.fit_tuned(X[rows_tr], y[rows_tr])
    return m.predict(X[rows_te])


def _curve_job(job):
    import winning_config as wc
    model, frac, seed = job
    z = data()
    tr = z["split"] == "train"
    va = z["split"] == "val"
    rng = np.random.default_rng(1000 * seed + int(frac * 100))
    keep = set()
    for ds in sorted(set(z["dataset"][tr])):
        subs = sorted(set(z["subject"][tr & (z["dataset"] == ds)]))
        n = max(1, int(round(frac * len(subs))))
        keep |= {(ds, s) for s in rng.choice(subs, n, replace=False)}
    rows = tr & np.array([(d, s) in keep for d, s in zip(z["dataset"], z["subject"])])
    pred = fit_predict(model, rows, va)
    return dict(model=model, fraction=frac, seed=seed, subjects=len(keep), trials=int(rows.sum()),
                dataset_macro=float(wc.dataset_macro(z["label"][va], pred, z["dataset"][va])[0]))


def _lodo_job(job):
    from sklearn.metrics import balanced_accuracy_score
    model, target, k, seed = job
    z = data()
    others = sorted(set(z["dataset"]) - {target})
    rng = np.random.default_rng(7919 * seed + 31 * k + others.index(others[0]))
    pick = set(rng.choice(others, k, replace=False))
    rows_tr = (z["split"] == "train") & np.isin(z["dataset"], list(pick))
    rows_te = (z["split"] == "val") & (z["dataset"] == target)
    pred = fit_predict(model, rows_tr, rows_te)
    return dict(model=model, target=target, k=k, seed=seed, train_datasets=sorted(pick),
                balanced=float(balanced_accuracy_score(z["label"][rows_te], pred)))


def slope(rows):
    """Points per doubling of training subjects: least squares of mean accuracy on log2(subjects)."""
    xs = np.log2([r["subjects"] for r in rows])
    ys = np.array([r["dataset_macro"] for r in rows]) * 100
    b = np.polyfit(xs, ys, 1)[0]
    # spread: refit per seed (fractions share seeds)
    per_seed = []
    for s in sorted({r["seed"] for r in rows}):
        rr = [r for r in rows if r["seed"] == s or r["fraction"] == 1.0]
        if len({r["fraction"] for r in rr}) >= 3:
            per_seed.append(np.polyfit(np.log2([r["subjects"] for r in rr]),
                                       [r["dataset_macro"] * 100 for r in rr], 1)[0])
    return round(float(b), 2), round(float(np.std(per_seed)), 2)


def main():
    os.makedirs(OUT, exist_ok=True)
    data()
    t0 = time.time()
    jobs = [(m, f, s) for m in ("linear16", "gbm16", "gbm194") for f in FRACTIONS
            for s in range(1 if f == 1.0 else SEEDS)]
    datasets = sorted(set(data()["dataset"]))
    lodo = [(m, d, k, s) for m in ("linear16", "gbm194") for d in datasets for k in LODO_K
            for s in range(1 if k == 8 else LODO_SEEDS)]
    with Pool(6) as pool:
        curve = pool.map(_curve_job, jobs)
        print(f"curve done ({time.time() - t0:.0f}s)", flush=True)
        lodo_rows = pool.map(_lodo_job, lodo)
    print(f"lodo done ({time.time() - t0:.0f}s)", flush=True)
    res = {"validation": {"subjects": 136, "trials": 5722}, "chance": 1 / 3, "curve": {}, "lodo": {}}
    for m in ("linear16", "gbm16", "gbm194"):
        rows = [r for r in curve if r["model"] == m]
        table = {}
        for f in FRACTIONS:
            rr = [r for r in rows if r["fraction"] == f]
            acc = np.array([r["dataset_macro"] for r in rr])
            table[str(f)] = dict(subjects=int(np.mean([r["subjects"] for r in rr])),
                                 mean=round(float(acc.mean()), 4), sd=round(float(acc.std()), 4), runs=len(rr))
        b, sd = slope(rows)
        res["curve"][m] = dict(by_fraction=table, points_per_doubling=b, slope_sd_across_seeds=sd)
    for m in ("linear16", "gbm194"):
        rows = [r for r in lodo_rows if r["model"] == m]
        res["lodo"][m] = {str(k): dict(
            mean_balanced_over_held_out_datasets=round(float(np.mean(
                [np.mean([r["balanced"] for r in rows if r["k"] == k and r["target"] == d]) for d in datasets])), 4))
            for k in LODO_K}
    res["runs"] = dict(curve=curve, lodo=lodo_rows)
    with open(os.path.join(OUT, "learning_curve.json"), "w") as fh:
        json.dump(res, fh, indent=2)
    print(json.dumps({k: v for k, v in res.items() if k != "runs"}, indent=2))


# ------------------------------------------------------------------ regularisation check (is the late jump tuning?)

GRID = [dict(max_depth=2, learning_rate=0.05, max_iter=200, l2_regularization=10.0),
        dict(max_depth=3, learning_rate=0.05, max_iter=300, l2_regularization=1.0),
        dict(max_depth=4, learning_rate=0.05, max_iter=300, l2_regularization=1.0),   # = TUNED
        dict(max_depth=4, learning_rate=0.05, max_iter=150, l2_regularization=10.0)]


def _reg_job(job):
    """gbm194 at one fraction/seed, hyperparameters chosen by 3-fold subject-grouped CV INSIDE the subsample."""
    import winning_config as wc
    frac, seed = job
    z = data()
    tr = z["split"] == "train"
    va = z["split"] == "val"
    rng = np.random.default_rng(1000 * seed + int(frac * 100))      # same draws as the main curve
    keep = set()
    for ds in sorted(set(z["dataset"][tr])):
        subs = sorted(set(z["subject"][tr & (z["dataset"] == ds)]))
        n = max(1, int(round(frac * len(subs))))
        keep |= {(ds, s) for s in rng.choice(subs, n, replace=False)}
    rows = np.flatnonzero(tr & np.array([(d, s) in keep for d, s in zip(z["dataset"], z["subject"])]))
    groups = np.array([f"{d}/{s}" for d, s in zip(z["dataset"][rows], z["subject"][rows])])
    cv = [wc.cv_dataset_macro(z["R"][rows], z["label"][rows], groups, z["dataset"][rows], g) for g in GRID]
    best = GRID[int(np.argmax(cv))]
    m = wc.fit_tuned(z["R"][rows], z["label"][rows], params=best)
    acc = wc.dataset_macro(z["label"][va], m.predict(z["R"][va]), z["dataset"][va])[0]
    return dict(fraction=frac, seed=seed, subjects=len(keep), cv=[round(c, 4) for c in cv], best=best,
                dataset_macro=float(acc))


def regularised():
    jobs = [(f, s) for f in (0.25, 0.5, 1.0) for s in range(1 if f == 1.0 else 3)]
    with Pool(6) as pool:
        rows = pool.map(_reg_job, jobs)
    out = {str(f): dict(mean=round(float(np.mean([r["dataset_macro"] for r in rows if r["fraction"] == f])), 4),
                        runs=[r for r in rows if r["fraction"] == f]) for f in (0.25, 0.5, 1.0)}
    with open(os.path.join(OUT, "learning_curve_regularised.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    for f, v in out.items():
        print(f, v["mean"], [(r["dataset_macro"], r["best"]["max_depth"], r["best"]["l2_regularization"]) for r in v["runs"]])


if __name__ == "__main__":
    regularised() if sys.argv[1:] == ["regularised"] else main()
