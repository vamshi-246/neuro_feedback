"""Scoring for continuous_pain.py (see its docstring for the data and the causal feature pipeline).

Model: ridge regression from causally normalised log band powers (expanding per-subject z-score: each window uses
only the subject's earlier windows) to the VAS rating L seconds later (the rating is a delayed report). L, the ridge
penalty and the channel set are chosen by 5-fold subject-grouped CV on the 92 dev subjects only; the 31 held-out
subjects are scored once at the end. First 30 s of every run are not scored (normaliser warm-up, thermode ramp).

Per-subject metrics (the subject is the statistical unit):
  r_time        Pearson r between prediction and rating over the run
  null_sig      r above the 95th percentile of 200 circular shifts of the prediction (autocorrelation-aware)
  block_rho     Spearman over the 9 blocks (block mean prediction vs block mean rating)
  transitions   sign agreement of the prediction change with the rating change at the 8 level steps, which go up and
                down (p50->p150->p100->p50->p150->p100->p150->p50->p100), so monotonic drift cannot pass it (chance 0.5)
  rank3         per subject, the 3 blocks with highest mean prediction called 150, lowest 3 called 50 (chance 1/3)
Across subjects: r between each subject's mean prediction and mean rating (between-person level).
Baselines with the same metrics: time-in-run only (cubic), thermode temperature only (current and 10 s mean).
"""
import json
import os

import numpy as np
from scipy.stats import spearmanr

import continuous_pain as cp

LAGS = [0, 2, 4, 6, 8, 10]
ALPHAS = [1.0, 10.0, 100.0, 1000.0]
WARM = 30
SHIFTS = 200
MOTOR = {"C3", "C4", "C1", "C2", "C5", "C6", "FC3", "FC4", "CP3", "CP4", "FC1", "FC2", "CP1", "CP2"}
TEMPORAL = {"T7", "T8", "FT9", "FT10", "TP9", "TP10", "FT7", "FT8", "TP7", "TP8"}


def load(sub, task="thermalactive"):
    z = np.load(os.path.join(cp.CACHE, f"{sub}_{task}.npz"))
    return {k: z[k] for k in z.files}


def causal_z(F):
    """Expanding z-score over time per feature (only past and current windows)."""
    n = np.arange(1, F.shape[0] + 1)[:, None]
    m = np.cumsum(F, axis=0) / n
    v = np.cumsum(F ** 2, axis=0) / n - m ** 2
    return (F - m) / np.sqrt(np.maximum(v, 1e-6))


def feature_matrix(d, chset, bands=(0, 1, 2, 3, 4)):
    ch = list(d["ch"])
    if chset == "cz3":
        idx = [ch.index(c) for c in ("Cz", "C3", "C4")]
    elif chset == "full":
        idx = list(range(len(ch)))
    elif chset == "no_motor":
        idx = [i for i, c in enumerate(ch) if c not in MOTOR]
    elif chset == "no_temporal":
        idx = [i for i, c in enumerate(ch) if c not in TEMPORAL]
    F = d["feats"][:, idx][:, :, list(bands)].reshape(d["feats"].shape[0], -1).astype(np.float64)
    return causal_z(F)


def target(d, lag):
    r = d["rating"].astype(np.float64)
    y = np.full(r.size, np.nan)
    y[:r.size - lag] = r[lag:]
    return y


def blocks(d):
    """Block index per window from the stim code (changes of level), 0..8; -1 before the first block."""
    s = np.round(d["stim"]).astype(int)
    b, cur, out = -1, None, np.full(s.size, -1)
    for i, v in enumerate(s):
        if v in (50, 100, 150) and v != cur:
            b += 1
            cur = v
        out[i] = b if cur is not None else -1
    return out


def ridge_fit(X, y, alpha):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Xs = (X - mu) / sd
    w = np.linalg.solve(Xs.T @ Xs + alpha * np.eye(X.shape[1]), Xs.T @ (y - y.mean()))
    return lambda Z: ((Z - mu) / sd) @ w + y.mean()


def baseline_X(d, kind):
    t = d["t"]
    if kind == "time":
        u = t / 500.0
        return np.stack([u, u ** 2, u ** 3], 1)
    th = d["thermode"].astype(np.float64)
    c = np.concatenate([[0.0], np.cumsum(th)])
    k = np.arange(th.size)
    m10 = (c[k + 1] - c[np.maximum(k + 1 - 10, 0)]) / np.minimum(k + 1, 10)
    return np.stack([th, m10], 1)


def design(subs, spec, lag):
    Xs, ys, gs, ds = [], [], [], []
    for s in subs:
        d = DATA[s]
        X = feature_matrix(d, spec["chset"], spec.get("bands", (0, 1, 2, 3, 4))) if spec["kind"] == "eeg" \
            else baseline_X(d, spec["kind"])
        if spec.get("plus_temp"):
            X = np.hstack([X, baseline_X(d, "temp")])
        y = target(d, lag)
        m = np.isfinite(y) & (np.arange(y.size) >= WARM)
        Xs.append(X[m]), ys.append(y[m]), gs.append(np.full(m.sum(), s, dtype=object)), ds.append((s, m))
    return np.vstack(Xs), np.concatenate(ys), np.concatenate(gs), ds


def subject_metrics(d, pred, lag, rng, skip_after_step=0):
    y = target(d, lag)
    blk = blocks(d)
    m = np.isfinite(y) & (np.arange(y.size) >= WARM)
    if skip_after_step:
        steps = np.flatnonzero(np.diff(blk) != 0) + 1
        for st in steps:
            m[st:st + skip_after_step] = False
    p, yy = pred[m], y[m]
    r = float(np.corrcoef(p, yy)[0, 1]) if p.std() > 0 and yy.std() > 0 else 0.0
    null = [np.corrcoef(np.roll(p, rng.integers(30, p.size - 30)), yy)[0, 1] for _ in range(SHIFTS)]
    bm = blk[m]
    ids = [b for b in range(9) if (bm == b).sum() > 5]
    bp = np.array([p[bm == b].mean() for b in ids])
    br = np.array([yy[bm == b].mean() for b in ids])
    rho = float(spearmanr(bp, br)[0]) if len(ids) >= 4 else np.nan
    # transitions: change in mean prediction 10-25 s after a step vs the 15 s before; same for the rating
    steps = np.flatnonzero(np.diff(blk) != 0) + 1
    agree = []
    for st in steps:
        if st - 15 < WARM or st + 25 > pred.size - lag:
            continue
        dp = pred[st + 10:st + 25].mean() - pred[st - 15:st].mean()
        dr = y[st + 10:st + 25].mean() - y[st - 15:st].mean()
        if abs(dr) > 1e-9:
            agree.append(np.sign(dp) == np.sign(dr))
    lvl = np.array([int(np.round(np.median(d["stim"][blk == b]))) for b in ids])
    order = np.argsort(bp)
    call = np.empty(len(ids), int)
    call[order[:3]], call[order[3:6]], call[order[6:]] = 50, 100, 150
    return dict(r_time=r, null_sig=bool(r > np.percentile(null, 95)), block_rho=rho,
                transitions=float(np.mean(agree)) if agree else np.nan, n_transitions=len(agree),
                rank3=float((call == lvl).mean()), mean_pred=float(p.mean()), mean_rating=float(yy.mean()))


def summarise(rows):
    a = lambda k: np.array([r[k] for r in rows], float)  # noqa: E731
    out = dict(subjects=len(rows),
               r_time_median=round(float(np.nanmedian(a("r_time"))), 3),
               r_time_mean=round(float(np.nanmean(a("r_time"))), 3),
               frac_beyond_circular_null=round(float(np.mean(a("null_sig"))), 3),
               block_rho_median=round(float(np.nanmedian(a("block_rho"))), 3),
               transition_sign_agreement=round(float(np.nanmean(a("transitions"))), 3),
               rank3_accuracy=round(float(np.nanmean(a("rank3"))), 3),
               between_person_r=round(float(np.corrcoef(a("mean_pred"), a("mean_rating"))[0, 1]), 3))
    return out


DATA = {}


def cv_eval(subs, spec, lag, alpha, folds=5, seed=0, skip=0):
    rng = np.random.default_rng(seed)
    order = list(rng.permutation(subs))
    parts = [order[i::folds] for i in range(folds)]
    rows = []
    for k in range(folds):
        test = parts[k]
        train = [s for s in subs if s not in test]
        X, y, _, _ = design(train, spec, lag)
        f = ridge_fit(X, y, alpha)
        for s in test:
            d = DATA[s]
            Xs = feature_matrix(d, spec["chset"], spec.get("bands", (0, 1, 2, 3, 4))) if spec["kind"] == "eeg" \
                else baseline_X(d, spec["kind"])
            if spec.get("plus_temp"):
                Xs = np.hstack([Xs, baseline_X(d, "temp")])
            rows.append(dict(subject=s, **subject_metrics(d, f(Xs), lag, rng, skip)))
    return rows


def score():
    sp = cp.split()
    for s in sp["dev"] + sp["held_out"]:
        DATA[s] = load(s)
    dev = sp["dev"]
    res = {"split": {k: (len(v) if isinstance(v, list) else v) for k, v in sp.items()}, "dev_cv": {}}
    # 1. lag and alpha on dev CV, full cap (selection uses transition agreement + r, both on dev only)
    grid = {}
    for lag in LAGS:
        for alpha in ALPHAS:
            s_ = summarise(cv_eval(dev, dict(kind="eeg", chset="full"), lag, alpha))
            grid[f"lag{lag}_a{alpha:g}"] = s_
            print(f"  full lag {lag:>2} alpha {alpha:>6g}: {s_}", flush=True)
    best = max(grid, key=lambda k: grid[k]["r_time_median"])
    lag, alpha = int(best.split("_")[0][3:]), float(best.split("_a")[1])
    res["dev_cv"]["grid_full"] = grid
    res["chosen"] = dict(lag_s=lag, alpha=alpha, rule="max median r_time on dev CV")
    specs = {
        "eeg_full": dict(kind="eeg", chset="full"),
        "eeg_cz3": dict(kind="eeg", chset="cz3"),
        "eeg_no_motor": dict(kind="eeg", chset="no_motor"),
        "eeg_no_temporal": dict(kind="eeg", chset="no_temporal"),
        "eeg_no_gamma": dict(kind="eeg", chset="full", bands=(0, 1, 2, 3)),
        "time_only": dict(kind="time"),
        "temperature_only": dict(kind="temp"),
        "eeg_full_plus_temperature": dict(kind="eeg", chset="full", plus_temp=True),
    }
    for name, spec in specs.items():
        res["dev_cv"][name] = summarise(cv_eval(dev, spec, lag, alpha))
        print(f"  dev {name}: {res['dev_cv'][name]}", flush=True)
    res["dev_cv"]["eeg_full_skip_5s_after_steps"] = summarise(cv_eval(dev, specs["eeg_full"], lag, alpha, skip=5))
    # 2. held-out, once: train on all dev
    rng = np.random.default_rng(1)
    res["held_out"] = {}
    for name in ("eeg_full", "eeg_cz3", "time_only", "temperature_only", "eeg_full_plus_temperature"):
        spec = specs[name]
        X, y, _, _ = design(dev, spec, lag)
        f = ridge_fit(X, y, alpha)
        rows = []
        for s in sp["held_out"]:
            d = DATA[s]
            Xs = feature_matrix(d, spec["chset"], spec.get("bands", (0, 1, 2, 3, 4))) if spec["kind"] == "eeg" \
                else baseline_X(d, spec["kind"])
            if spec.get("plus_temp"):
                Xs = np.hstack([Xs, baseline_X(d, "temp")])
            rows.append(dict(subject=s, **subject_metrics(d, f(Xs), lag, rng)))
        res["held_out"][name] = dict(summary=summarise(rows), per_subject=rows)
        print(f"  HELD-OUT {name}: {res['held_out'][name]['summary']}", flush=True)
    res["latency_s"] = f"2 s window + estimate aligned to the rating {lag} s later"
    with open(os.path.join(cp.OUT, "continuous_pain.json"), "w") as fh:
        json.dump(res, fh, indent=2, default=float)


# ------------------------------------------------------------------ passive transfer (no slider, same heat)

def thermode_metrics(d, pred, rng):
    """Like subject_metrics, but against the thermode temperature (available in active AND passive runs)."""
    th = d["thermode"].astype(np.float64)
    blk = blocks(d)
    m = np.arange(th.size) >= WARM
    p, y = pred[m], th[m]
    r = float(np.corrcoef(p, y)[0, 1])
    null = [np.corrcoef(np.roll(p, rng.integers(30, p.size - 30)), y)[0, 1] for _ in range(SHIFTS)]
    bm = blk[m]
    ids = [b for b in range(9) if (bm == b).sum() > 5]
    bp = np.array([p[bm == b].mean() for b in ids])
    lvl = np.array([int(np.round(np.median(d["stim"][blk == b]))) for b in ids])
    rho = float(spearmanr(bp, lvl)[0]) if len(ids) >= 4 else np.nan
    steps = np.flatnonzero(np.diff(blk) != 0) + 1
    agree = []
    for st in steps:
        if st - 15 < WARM or st + 25 > pred.size:
            continue
        dp = pred[st + 10:st + 25].mean() - pred[st - 15:st].mean()
        dt = th[st + 10:st + 25].mean() - th[st - 15:st].mean()
        if abs(dt) > 0.2:
            agree.append(np.sign(dp) == np.sign(dt))
    return dict(r_time=r, null_sig=bool(r > np.percentile(null, 95)), block_rho=rho,
                transitions=float(np.mean(agree)) if agree else np.nan, rank3=np.nan,
                mean_pred=float(p.mean()), mean_rating=float(y.mean()))


def passive_transfer():
    sp = cp.split()
    for s in sp["dev"] + sp["held_out"]:
        DATA[s] = load(s)
    res = json.load(open(os.path.join(cp.OUT, "continuous_pain.json")))
    lag, alpha = res["chosen"]["lag_s"], res["chosen"]["alpha"]
    out = {}
    for chset in ("full", "cz3"):
        spec = dict(kind="eeg", chset=chset)
        X, y, _, _ = design(sp["dev"], spec, lag)
        f = ridge_fit(X, y, alpha)
        rng = np.random.default_rng(2)
        act, pas = [], []
        for s in sp["held_out"]:
            pp = os.path.join(cp.CACHE, f"{s}_thermalpassive.npz")
            if not os.path.exists(pp):
                continue
            dp = load(s, "thermalpassive")
            if np.round(dp["stim"]).max() < 50:
                continue
            act.append(dict(subject=s, **thermode_metrics(DATA[s], f(feature_matrix(DATA[s], chset)), rng)))
            pas.append(dict(subject=s, **thermode_metrics(dp, f(feature_matrix(dp, chset)), rng)))
        keys = ("r_time_median", "frac_beyond_circular_null", "block_rho_median", "transition_sign_agreement")
        out[chset] = dict(subjects=len(pas),
                          active_vs_thermode={k: v for k, v in summarise(act).items() if k in keys},
                          passive_vs_thermode={k: v for k, v in summarise(pas).items() if k in keys},
                          per_subject=dict(active=act, passive=pas))
        print(f"  {chset}: active {out[chset]['active_vs_thermode']}\n        passive {out[chset]['passive_vs_thermode']}",
              flush=True)
    with open(os.path.join(cp.OUT, "passive_transfer.json"), "w") as fh:
        json.dump(out, fh, indent=2, default=float)
