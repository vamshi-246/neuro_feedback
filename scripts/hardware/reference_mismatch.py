#!/usr/bin/env python3
"""Reference-mismatch cost (PLAN Phase 5, T2; RTL_REPORT.md open issue 2).

The model was trained on the lab's average-re-referenced derivatives: "Cz" there is
Cz_raw minus the mean of all 32-64 scalp channels. A three-electrode device can't form that
average. It would record against a physical reference instead, here linked mastoids. This script
measures what that costs, for the 16 deployed features (no-MVAR list, so the RTL stays as is).

Re-referencing is exact from the stored data. The average reference is subtracted from every
channel alike, so Cz_avg - mean(M1, M2)_avg = Cz_raw - mean(M1, M2)_raw. ICA cleaning stays (not
undone here), so this isolates the reference effect alone.

Reference pair per dataset (no channel is present in all nine):
    M1/M2     ds005285, ds005286, ds005291          true mastoids
    TP9/TP10  ds005280, ds005289, ds005473          mastoid sites (10-10 names)
    TP7/TP8   ds005284, ds005292, ds005293          nearest temporal sites; no mastoid recorded

Three scores, all on the validation subjects, dataset-macro balanced accuracy, 8-bit hardware
path (q codes, Wq/bq as in evaluate_golden.py):
    control      features recomputed with the average reference, head refitted here on training
                 subjects. Must reproduce the deployed 0.4384, which checks this pipeline.
    deployed@ref the shipped weights and 8-bit bounds applied to mastoid-referenced features:
                 a device built today, no retraining.
    refit@ref    head and 8-bit bounds refitted on mastoid-referenced training features. Same 16
                 features, so only the ROM files would change.
Test subjects are never loaded.

    .venv/bin/python scripts/hardware/reference_mismatch.py extract   # ~20 min, needs data_cache/
    .venv/bin/python scripts/hardware/reference_mismatch.py score     # seconds
    .venv/bin/python scripts/hardware/reference_mismatch.py golden    # ~15 min on 8 cores

`golden` checks the hardware claim: it builds the refit@mastoid model in memory (nothing is
written to RTL/mem/ or deployment_model.json), builds its ROMs with hw_golden (whose width asserts
catch any threshold or weight overflow), runs the bit-exact integer model on mastoid-referenced
validation epochs, and compares its classes with the float refit@mastoid prediction. It also
reports how often the 20-bit input (+-512 uV) clips under each reference.
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO, "scripts", "preprocessing"))

OUT_DIR = os.path.join(REPO, "outputs", "reference_mismatch")
FEATURES = os.path.join(OUT_DIR, "features.npz")
REF_PAIRS = {
    "ds005285": ("M1", "M2"), "ds005286": ("M1", "M2"), "ds005291": ("M1", "M2"),
    "ds005280": ("TP9", "TP10"), "ds005289": ("TP9", "TP10"), "ds005473": ("TP9", "TP10"),
    "ds005284": ("TP7", "TP8"), "ds005292": ("TP7", "TP8"), "ds005293": ("TP7", "TP8"),
}


def split_subjects():
    """(train, validation) subject keys of the locked split, rebuilt as in val_split.py."""
    from train_lstm import subject_split
    import val_split as vs
    with open(vs.QC_PATH, encoding="utf-8") as fh:
        keys = json.load(fh)["successful_subject_keys"]
    ds = np.array([k[0] for k in keys])
    ss = np.array([k[1] for k in keys])
    tr, va, _test = subject_split(ds, ss, seed=vs.SPLIT_SEED)
    return sorted(tr), sorted(va)


def _subject(job):
    """Both feature versions for one subject's admitted trials (admission as hw_common)."""
    import hw_common as hc
    from build_dataset import ONSET_TOLERANCE_SAMPLES
    from dataset_registry import REGISTRY
    from eeglab_io import load_recording, pick_channels
    from feature_extraction import bin_rating

    ds, sub, split = job
    spec = REGISTRY[ds]
    stem = os.path.join(REPO, "data_cache", ds, f"{sub}_{spec.derivative_stage}")
    rec = load_recording(ds, sub, stem + ".set", stem + ".fdt")
    expected = spec.pre_stim_s * rec.srate
    keep = []
    for t in range(rec.data.shape[2]):
        onset = float(rec.onset_samples[t])
        if not rec.trial_ok[t] or not np.isfinite(onset):
            continue
        if abs(onset - expected) > ONSET_TOLERANCE_SAMPLES:
            continue
        if not str(rec.event_types[t]).strip():
            continue
        keep.append(t)
    if not keep:
        return None
    onset = int(round(expected))
    ch = pick_channels(rec.channel_labels, hc.CHANNELS + list(REF_PAIRS[ds]))
    x = rec.data[np.ix_(ch, np.arange(rec.data.shape[1]), keep)].astype(np.float64)
    avg = x[:3]
    ref = x[3:5].mean(axis=0, keepdims=True)
    mastoid = avg - ref
    n = len(keep)
    return dict(
        f_avg=hc.float_features(avg, onset), f_ref=hc.float_features(mastoid, onset),
        label=np.array([bin_rating(r) for r in rec.ratings[keep]], np.int8),
        dataset=np.array([ds] * n), subject=np.array([sub] * n),
        split=np.array([split] * n), epoch=np.array(keep, np.int32) + 1)


def extract(args):
    tr, va = split_subjects()
    jobs = [(d, s, "train") for d, s in tr] + [(d, s, "val") for d, s in va]
    parts, t0 = [], time.time()
    with Pool(args.workers) as pool:
        for i, part in enumerate(pool.imap(_subject, jobs)):
            if part is not None:
                parts.append(part)
            if (i + 1) % 25 == 0 or i + 1 == len(jobs):
                print(f"  {i + 1}/{len(jobs)} subjects ({time.time() - t0:.0f}s)", flush=True)
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    os.makedirs(OUT_DIR, exist_ok=True)
    np.savez_compressed(FEATURES, **out)
    print(f"{len(out['label'])} trials -> {FEATURES}")


def hw_predict(X, W_eff, b_eff, lo, hi):
    """The hardware path: 8-bit codes, then Wq/bq (evaluate_golden.py)."""
    from rich_feature_extraction import apply_uint8_bounds
    q = apply_uint8_bounds(X, lo, hi).astype(np.int64)
    Wq, bq = W_eff * (hi - lo) / 255.0, b_eff + W_eff @ lo
    return np.argmax(q @ Wq.T + bq, axis=1)


def refit(X_tr, y_tr):
    """Head and 8-bit bounds exactly as export_deployment.py fits them."""
    from export_deployment import fit_head, fold_standardization
    from rich_feature_extraction import fit_uint8_bounds
    mean, sd, W, b = fit_head(X_tr, y_tr, 3)
    W_eff, b_eff = fold_standardization(mean, sd, W, b)
    lo, hi = fit_uint8_bounds(X_tr)
    return W_eff, b_eff, lo, hi


def score(args):
    import hw_common as hc
    import winning_config as wc
    z = np.load(FEATURES)
    y, d, sp = z["label"], z["dataset"], z["split"]
    tr, va = sp == "train", sp == "val"
    model = hc.load_model()
    W_dep = np.array(model["folded_form"]["W_eff"])
    b_dep = np.array(model["folded_form"]["b_eff"])
    lo_dep = np.array([c["quantizer_low"] for c in model["columns"]])
    hi_dep = np.array([c["quantizer_high"] for c in model["columns"]])

    def macro(pred):
        return wc.dataset_macro(y[va], pred[va], d[va])[0]

    def per_dataset(pred):
        from sklearn.metrics import balanced_accuracy_score
        return {ds: round(float(balanced_accuracy_score(y[va & (d == ds)], pred[va & (d == ds)])), 4)
                for ds in sorted(set(d[va].tolist()))}

    preds = {
        "deployed@avg (sanity: must be 0.4384)": hw_predict(z["f_avg"], W_dep, b_dep, lo_dep, hi_dep),
        "control: refit@avg": hw_predict(z["f_avg"], *refit(z["f_avg"][tr], y[tr])),
        "deployed@mastoid (no retrain)": hw_predict(z["f_ref"], W_dep, b_dep, lo_dep, hi_dep),
        "refit@mastoid (ROM-only retrain)": hw_predict(z["f_ref"], *refit(z["f_ref"][tr], y[tr])),
    }
    fa, fr = z["f_avg"][va], z["f_ref"][va]
    names = [c["name"] for c in model["columns"]]
    corr = [float(np.corrcoef(fa[:, i], fr[:, i])[0, 1]) for i in range(fa.shape[1])]
    q_dep_avg = (preds["deployed@avg (sanity: must be 0.4384)"])
    result = {
        "trials": {"train": int(tr.sum()), "validation": int(va.sum())},
        "subjects": {"train": len(set(zip(d[tr], z["subject"][tr]))),
                     "validation": len(set(zip(d[va], z["subject"][va])))},
        "reference_pairs": REF_PAIRS,
        "dataset_macro_validation": {k: macro(p) for k, p in preds.items()},
        "per_dataset_validation": {k: per_dataset(p) for k, p in preds.items()},
        "class_agreement_with_deployed_avg": {
            k: float((p[va] == q_dep_avg[va]).mean()) for k, p in preds.items()},
        "feature_corr_avg_vs_mastoid_validation": dict(zip(names, [round(c, 4) for c in corr])),
    }
    true_mastoid = va & np.isin(d, [k for k, v in REF_PAIRS.items() if v != ("TP7", "TP8")])
    result["dataset_macro_validation_true_mastoid_6_datasets"] = {
        k: wc.dataset_macro(y[true_mastoid], p[true_mastoid], d[true_mastoid])[0]
        for k, p in preds.items()}
    for k, v in result["dataset_macro_validation"].items():
        print(f"  {k:<40} {v:.4f}   (6 true-mastoid datasets: "
              f"{result['dataset_macro_validation_true_mastoid_6_datasets'][k]:.4f})")
    path = os.path.join(OUT_DIR, "reference_mismatch.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    print(f"  -> {path}")


def refit_model():
    """The shipped model dict with refit@mastoid weights and bounds (in memory only)."""
    import copy
    import hw_common as hc
    z = np.load(FEATURES)
    tr = z["split"] == "train"
    W_eff, b_eff, lo, hi = refit(z["f_ref"][tr], z["label"][tr])
    model = copy.deepcopy(hc.load_model())
    model["folded_form"] = {"W_eff": W_eff.tolist(), "b_eff": b_eff.tolist()}
    for i, col in enumerate(model["columns"]):
        col["quantizer_low"], col["quantizer_high"] = float(lo[i]), float(hi[i])
    return model


def _golden_subject(job):
    import hw_golden as hg
    ds, sub, model = job
    _, tables = hg.coef_rom()
    from build_dataset import ONSET_TOLERANCE_SAMPLES
    from dataset_registry import REGISTRY
    from eeglab_io import load_recording, pick_channels
    import hw_common as hc
    spec = REGISTRY[ds]
    stem = os.path.join(REPO, "data_cache", ds, f"{sub}_{spec.derivative_stage}")
    rec = load_recording(ds, sub, stem + ".set", stem + ".fdt")
    expected = spec.pre_stim_s * rec.srate
    keep = [t for t in range(rec.data.shape[2])
            if rec.trial_ok[t] and np.isfinite(float(rec.onset_samples[t]))
            and abs(float(rec.onset_samples[t]) - expected) <= ONSET_TOLERANCE_SAMPLES
            and str(rec.event_types[t]).strip()]
    if not keep:
        return None
    ch = pick_channels(rec.channel_labels, hc.CHANNELS + list(REF_PAIRS[ds]))
    x = rec.data[np.ix_(ch, np.arange(rec.data.shape[1]), keep)].astype(np.float64)
    mastoid = x[:3] - x[3:5].mean(axis=0, keepdims=True)
    lim = 512.0
    res = hg.golden(hg.quantize_input(mastoid), int(round(expected)), model, tables)
    return dict(dataset=np.array([ds] * len(keep)), subject=np.array([sub] * len(keep)),
                epoch=np.array(keep, np.int32) + 1,
                cls=np.array([r["cls"] for r in res], np.int8),
                clip_avg=float((np.abs(x[:3]) >= lim).mean()),
                clip_ref=float((np.abs(mastoid) >= lim).mean()),
                trials_clip_avg=int((np.abs(x[:3]) >= lim).any(axis=(0, 1)).sum()),
                trials_clip_ref=int((np.abs(mastoid) >= lim).any(axis=(0, 1)).sum()))


def golden(args):
    import hw_golden as hg
    model = refit_model()
    hg.thresholds(model)             # width asserts: threshold ROM must fit TH_W
    hg.weights(model)                # and the weight/bias ROM WT_W
    print("  refit ROMs fit the RTL widths (TH_W, WT_W asserts passed)", flush=True)
    _, va = split_subjects()
    parts, t0 = [], time.time()
    with Pool(args.workers) as pool:
        for i, part in enumerate(pool.imap_unordered(_golden_subject,
                                                     [(d, s, model) for d, s in va])):
            if part is not None:
                parts.append(part)
            if (i + 1) % 10 == 0 or i + 1 == len(va):
                print(f"  {i + 1}/{len(va)} subjects ({time.time() - t0:.0f}s)", flush=True)
    z = np.load(FEATURES)
    vmask = z["split"] == "val"
    W_eff = np.array(model["folded_form"]["W_eff"])
    b_eff = np.array(model["folded_form"]["b_eff"])
    lo = np.array([c["quantizer_low"] for c in model["columns"]])
    hi = np.array([c["quantizer_high"] for c in model["columns"]])
    pred_float = hw_predict(z["f_ref"][vmask], W_eff, b_eff, lo, hi)
    key_f = {(d, s, int(e)): p for d, s, e, p in zip(z["dataset"][vmask], z["subject"][vmask],
                                                     z["epoch"][vmask], pred_float)}
    agree = n = 0
    for p in parts:
        for d, s, e, c in zip(p["dataset"], p["subject"], p["epoch"], p["cls"]):
            n += 1
            agree += int(key_f[(d, s, int(e))] == c)
    import winning_config as wc
    y = {(d, s, int(e)): l for d, s, e, l in zip(z["dataset"][vmask], z["subject"][vmask],
                                                 z["epoch"][vmask], z["label"][vmask])}
    keys = [(d, s, int(e)) for p in parts for d, s, e in zip(p["dataset"], p["subject"], p["epoch"])]
    cls = np.concatenate([p["cls"] for p in parts])
    yy = np.array([y[k] for k in keys])
    dd = np.array([k[0] for k in keys])
    out = {
        "trials": n, "subjects": len(parts),
        "golden_vs_float_refit_mastoid_class_agreement": agree / n,
        "dataset_macro_golden_refit_mastoid": wc.dataset_macro(yy, cls, dd)[0],
        "input_clip_sample_fraction": {
            "avg": float(np.mean([p["clip_avg"] for p in parts])),
            "mastoid": float(np.mean([p["clip_ref"] for p in parts]))},
        "trials_with_any_clipped_sample": {
            "avg": int(sum(p["trials_clip_avg"] for p in parts)),
            "mastoid": int(sum(p["trials_clip_ref"] for p in parts))},
        "note": "refit model built in memory only; RTL/mem and deployment_model.json untouched",
    }
    print(json.dumps(out, indent=2))
    with open(os.path.join(OUT_DIR, "reference_mismatch_golden.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    e = sp.add_parser("extract")
    e.add_argument("--workers", type=int, default=6)
    sp.add_parser("score")
    g = sp.add_parser("golden")
    g.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    {"extract": extract, "score": score, "golden": golden}[a.cmd](a)


if __name__ == "__main__":
    main()
