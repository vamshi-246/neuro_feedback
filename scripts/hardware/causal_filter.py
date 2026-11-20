#!/usr/bin/env python3
"""Continuous-device feasibility, gates 1 and 2 (PLAN Phase 5, extended by the user 2026-11-21).

Gate 1, causal-filter cost. The deployed features use zero-phase sosfiltfilt (the RTL's
filtfilt_engine runs forward then reverse over a buffered epoch). A device that processes samples as
they arrive can only filter causally (sosfilt). Causal Butterworth filters delay each band by its
group delay (delta ~276 ms, theta ~207, beta ~49, gamma ~55, ERP ~29, broadband ~19 ms near band
centre), which moves responses out of the fixed post-onset windows. Variants, all on the same
admitted trials of the locked split, 16 deployed features, 8-bit hardware path:

    control            zero-phase, refit here on training subjects (checks the pipeline) and the
                       shipped weights (must give 0.4384)
    causal             sosfilt, shipped weights and bounds (a device built today, no retrain)
    causal refit       head + 8-bit bounds refit on causal training features (ROM-only change)
    causal + D         every window shifted later by D ms, D picked on training subjects only
                       (RTL window constants change; the forward-only filter is a simplification)
    causal + per-band  each band's output advanced by its own group delay (per-band window offsets)

Epochs start 1.0-1.1 s before the stimulus. A device filter would have run for minutes, so the
start transient is avoided by prefixing each epoch with an odd reflection of its first second
(as scipy does for filtfilt padding) and starting from the steady state of the first padded value.
Only the feature filters change: the lab's own EEGLAB band-pass/notch/low-pass (zero-phase FIR)
stay in the data, so this isolates the device-side filters.

Gate 2, trigger-error tolerance. Shipped model, zero-phase features, onset moved by
+-10/25/50/100/200 ms: how precisely a self-generated trigger has to land.

    .venv/bin/python scripts/hardware/causal_filter.py extract    # needs data_cache/
    .venv/bin/python scripts/hardware/causal_filter.py score
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy.signal import sosfilt, sosfilt_zi, sosfiltfilt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hw_common as hc  # noqa: E402
from hw_common import (BASE, W0, W1, N2_SEARCH, N2_MEAN, P2_MEAN, P2_END, RMS, RESP,  # noqa: E402
                       _sl)

REPO = hc.REPO
OUT_DIR = os.path.join(REPO, "outputs", "causal_filter")
FEATURES = os.path.join(OUT_DIR, "features.npz")
JITTER_MS = [-200, -100, -50, -25, -10, 10, 25, 50, 100, 200]
D_GRID_MS = list(range(0, 301, 10))
PAD = 1000
BAND_NAMES = [b[0] for b in hc.BANDS]


def group_delays_ms():
    """Group delay of each causal band filter near its geometric centre frequency, in samples."""
    from scipy.signal import sosfreqz
    out = {}
    for name, lo, hi in hc.BANDS:
        w, H = sosfreqz(hc.butter_sos(lo, hi), worN=1 << 14, fs=hc.FS)
        gd = -np.gradient(np.unwrap(np.angle(H)), 2 * np.pi * w) * hc.FS
        out[name] = int(round(gd[np.argmin(np.abs(w - np.sqrt(lo * hi)))]))
    return out


def causal(sos, x):
    """sosfilt along axis 1 of (ch, samples, trials), as if the filter had been running: odd
    reflection of the first PAD samples in front, steady-state start from the first padded value."""
    n = min(PAD, x.shape[1] - 1)
    pre = 2 * x[:, :1, :] - x[:, n:0:-1, :]
    xp = np.concatenate([pre, x], axis=1)
    zi = sosfilt_zi(sos)[:, :, None, None] * xp[None, :, 0, :][:, None, :, :]   # (sec, 2, ch, tr)
    zi = np.moveaxis(zi, 2, 1)                                                     # (sec, ch, 2, tr)
    y, _ = sosfilt(sos, xp, axis=1, zi=zi)
    return y[:, n:, :]


def filtered(data, mode, advance=None):
    """Band name -> filtered data. advance: per-band samples to shift the output earlier."""
    out = {}
    for name, lo, hi in hc.BANDS:
        sos = hc.butter_sos(lo, hi)
        y = sosfiltfilt(sos, data, axis=1) if mode == "zero_phase" else causal(sos, data)
        a = (advance or {}).get(name, 0)
        if a:
            y = np.concatenate([y[:, a:, :], np.repeat(y[:, -1:, :], a, axis=1)], axis=1)
        out[name] = y
    return out


def features(F, onset):
    """hw_common.float_features on pre-filtered bands (same formulas, same column order)."""
    def logpow(x, window):
        return np.log(np.maximum(np.mean(np.square(x[:, _sl(onset, window), :]), axis=1), 1e-12))
    cz, c3, c4 = 0, 1, 2
    delta, theta, beta, gamma = F["delta"], F["theta"], F["beta"], F["gamma"]
    erp = F["erp"][cz]
    erp = erp - erp[_sl(onset, BASE)].mean(axis=0)
    broad = F["broad"][cz][_sl(onset, RESP)]
    n2_seg = erp[_sl(onset, N2_SEARCH)]
    n2 = n2_seg.min(axis=0)
    n2_idx = n2_seg.argmin(axis=0) + onset + N2_SEARCH[0]
    p2 = np.array([erp[n2_idx[t] + 1:onset + P2_END, t].max() for t in range(erp.shape[1])])
    d_w0, d_w1 = logpow(delta, W0), logpow(delta, W1)
    t_w0, b_w0, g_w0 = logpow(theta, W0), logpow(beta, W0), logpow(gamma, W0)
    resp = delta[:, _sl(onset, RESP), :]
    c = resp - resp.mean(axis=1, keepdims=True)
    coupling = (c[c3] * c[c4]).sum(0) / np.maximum(
        np.sqrt((c[c3] ** 2).sum(0)) * np.sqrt((c[c4] ** 2).sum(0)), 1e-12)
    mobility = np.sqrt(np.var(np.diff(broad, axis=0), axis=0) / np.var(broad, axis=0))
    cols = {
        "Cz:delta:w0:log_absolute": d_w0[cz],
        "Cz:erp_erp_rms": np.sqrt(np.mean(np.square(erp[_sl(onset, RMS)]), axis=0)),
        "Cz:theta:w0:log_absolute": t_w0[cz],
        "C3-C4:delta:coupling": coupling,
        "Cz:erp_p2_amplitude": p2,
        "Cz:erp_n2p2_amplitude": p2 - n2,
        "Cz:erp_n2_amplitude": n2,
        "C3:delta:w0:log_absolute": d_w0[c3],
        "Cz:w0:delta_over_gamma": d_w0[cz] - g_w0[cz],
        "Cz:delta:w1:log_absolute": d_w1[cz],
        "C4:delta:w0:log_absolute": d_w0[c4],
        "C4:w0:beta_over_delta": b_w0[c4] - d_w0[c4],
        "Cz:erp_p2_window_mean": erp[_sl(onset, P2_MEAN)].mean(axis=0),
        "Cz:erp_n2_window_mean": erp[_sl(onset, N2_MEAN)].mean(axis=0),
        "Cz:w0:beta_over_delta": b_w0[cz] - d_w0[cz],
        "Cz:hjorth_mobility": mobility,
    }
    return np.stack([cols[c["name"]] for c in hc.load_model()["columns"]], axis=1)


def _subject(job):
    from feature_extraction import bin_rating
    ds, sub, split = job
    data, onset, epochs, ratings = hc.load_subject(ds, sub, with_ratings=True)
    if data.shape[2] == 0:
        return None
    n = data.shape[2]
    if onset + max(JITTER_MS + D_GRID_MS) + RESP[1] > data.shape[1] or onset + min(JITTER_MS) + BASE[0] < 0:
        raise ValueError(f"{ds} {sub}: epoch too short for the shift grid ({data.shape[1]} samples)")
    zp = filtered(data, "zero_phase")
    ca = filtered(data, "causal")
    pb = filtered(data, "causal", advance=group_delays_ms())
    return dict(
        f_zp=features(zp, onset),
        f_zp_ref=hc.float_features(data, onset) if split == "val" and sub.endswith("1") else None,
        f_jit=np.stack([features(zp, onset + j) for j in JITTER_MS], axis=0),
        f_ca=np.stack([features(ca, onset + d) for d in D_GRID_MS], axis=0),
        f_pb=features(pb, onset),
        label=np.array([bin_rating(r) for r in ratings], np.int8),
        dataset=np.array([ds] * n), subject=np.array([sub] * n),
        split=np.array([split] * n), epoch=epochs.astype(np.int32))


def extract(args):
    from reference_mismatch import split_subjects
    tr, va = split_subjects()
    jobs = [(d, s, "val") for d, s in va] + [(d, s, "train") for d, s in tr]
    parts, t0, checked = [], time.time(), 0
    with Pool(args.workers) as pool:
        for i, part in enumerate(pool.imap_unordered(_subject, jobs)):
            if part is not None:
                ref = part.pop("f_zp_ref")
                if ref is not None:      # features() must equal the float reference exactly
                    assert np.array_equal(ref, part["f_zp"]), "features() != hw_common.float_features"
                    checked += 1
                parts.append(part)
            if (i + 1) % 25 == 0 or i + 1 == len(jobs):
                print(f"  {i + 1}/{len(jobs)} subjects ({time.time() - t0:.0f}s)", flush=True)
    out = {k: np.concatenate([p[k] for p in parts], axis=1 if k in ("f_jit", "f_ca") else 0)
           for k in parts[0]}
    os.makedirs(OUT_DIR, exist_ok=True)
    np.savez_compressed(FEATURES, **out)
    print(f"{len(out['label'])} trials -> {FEATURES}; features() == float_features on {checked} subjects")


def score(args):
    import winning_config as wc
    from reference_mismatch import hw_predict, refit
    z = np.load(FEATURES)
    y, d, sp = z["label"], z["dataset"], z["split"]
    tr, va = sp == "train", sp == "val"
    model = hc.load_model()
    dep = (np.array(model["folded_form"]["W_eff"]), np.array(model["folded_form"]["b_eff"]),
           np.array([c["quantizer_low"] for c in model["columns"]]),
           np.array([c["quantizer_high"] for c in model["columns"]]))

    def macro(pred, rows):
        return round(float(wc.dataset_macro(y[rows], pred[rows], d[rows])[0]), 4)

    def refit_pred(X):
        return hw_predict(X, *refit(X[tr], y[tr]))

    ref_dep = hw_predict(z["f_zp"], *dep)
    res = {"trials": {"train": int(tr.sum()), "validation": int(va.sum())},
           "group_delay_ms_at_band_centre": group_delays_ms()}
    g1 = {
        "zero_phase, shipped model (must be 0.4384)": macro(ref_dep, va),
        "zero_phase, refit here (control)": macro(refit_pred(z["f_zp"]), va),
        "causal, shipped model (no retrain)": macro(hw_predict(z["f_ca"][0], *dep), va),
        "causal, refit (ROM-only)": macro(refit_pred(z["f_ca"][0]), va),
        "causal + per-band delay advance, refit": macro(refit_pred(z["f_pb"]), va),
    }
    # D picked on training subjects: refit on train, score train (in-sample, but no validation use)
    d_train = {}
    for k, D in enumerate(D_GRID_MS):
        X = z["f_ca"][k]
        d_train[D] = macro(hw_predict(X, *refit(X[tr], y[tr])), tr)
    best_D = max(d_train, key=d_train.get)
    kD = D_GRID_MS.index(best_D)
    g1[f"causal + global shift D={best_D} ms (D picked on training), refit"] = macro(
        refit_pred(z["f_ca"][kD]), va)
    g1[f"causal + global shift D={best_D} ms, shipped model"] = macro(hw_predict(z["f_ca"][kD], *dep), va)
    res["gate1_causal_filter_dataset_macro_validation"] = g1
    res["gate1_training_score_per_D_ms"] = d_train
    res["gate1_validation_per_D_ms_refit (diagnostic only, not used to pick D)"] = {
        D: macro(refit_pred(z["f_ca"][k]), va) for k, D in enumerate(D_GRID_MS)}
    res["gate1_class_agreement_with_zero_phase_shipped"] = {
        "causal, refit": float((refit_pred(z["f_ca"][0])[va] == ref_dep[va]).mean()),
        f"causal + D={best_D}, refit": float((refit_pred(z["f_ca"][kD])[va] == ref_dep[va]).mean())}
    g2 = {"0": g1["zero_phase, shipped model (must be 0.4384)"]}
    for k, j in enumerate(JITTER_MS):
        g2[str(j)] = macro(hw_predict(z["f_jit"][k], *dep), va)
    res["gate2_trigger_error_ms_vs_dataset_macro_shipped_model"] = dict(
        sorted(g2.items(), key=lambda kv: int(kv[0])))
    g2t = {"0": macro(ref_dep, tr)}
    for k, j in enumerate(JITTER_MS):
        g2t[str(j)] = macro(hw_predict(z["f_jit"][k], *dep), tr)
    res["gate2_same_on_training_subjects (consistency check; shipped model was fit on them)"] = dict(
        sorted(g2t.items(), key=lambda kv: int(kv[0])))
    res["chance"] = 1 / 3
    print(json.dumps(res, indent=2))
    path = os.path.join(OUT_DIR, "causal_filter.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)
    print(f"-> {path}")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    e = sp.add_parser("extract")
    e.add_argument("--workers", type=int, default=5)
    sp.add_parser("score")
    a = ap.parse_args()
    {"extract": extract, "score": score}[a.cmd](a)


if __name__ == "__main__":
    main()
