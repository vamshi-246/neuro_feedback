#!/usr/bin/env python3
"""Live preprocessing on the Zynq ARM: integer reference model, and what it costs.

Product view: amplifier (all scalp channels, 1 kHz) -> ARM (this chain) -> PL classifier.
In the lab the laptop only forwards the amplifier's raw samples, standing in for the front-end
chip; all preprocessing runs on the ARM (`ps_app/`). This module is the bit-exact reference the C
code must match, and the offline measurement of its accuracy on raw continuous recordings.

Chain per 1 kHz frame (all integer, so C and Python agree bit for bit):
  input    N channel samples, int24, LSB 2^-5 uV (31.25 nV, the BioSemi LSB; +-262 mV range)
  1  R_c = N * x_c - sum_j x_j        for c in Cz, C3, C4 only. Average reference, exact, scaled by N.
                                      (Filtering is linear, so referencing before filtering only the
                                      three picked channels equals filtering all N and then averaging.)
  2  X = R << FRAC; D += (X - D) >> 11; H = X - D
                                      1st-order high-pass (pole 1 - 2^-11, fc = 0.078 Hz): DC/drift
                                      removal only (raw offsets reach tens of mV), no multiply, D starts
                                      at the first sample (no transient). ~4.5 deg phase at 1 Hz; the PL's
                                      own zero-phase bands do the band-limiting.
  3  H clamped to +-4 mV (8x the PL input range), then a 2nd-order notch at 50 Hz, BW 4 Hz, DF1,
     Q28 coefficients (mains removal; the lab used a 48-58 Hz band-stop). Every int64 sum fits.
  4  out = round(V * 2^5 / (N * 2^FRAC)), saturated to signed 20 bit, LSB 2^-10 uV -> PL registers
  5  reject flag: any |out| > 100 uV on Cz/C3/C4 in -0.5..+1.0 s around the trigger (host-side here;
     on the ARM it is a per-sample compare)
Not on the ARM: the 30 Hz low-pass and ICA (both measured: no significant effect; RESULTS.md).
Rounding everywhere: round-half-up (floor((v + d/2) / d)), as in the RTL; C must use floor division.

    .venv/bin/python scripts/live/arm_chain.py download     # continuous recordings, validation subset
    .venv/bin/python scripts/live/arm_chain.py evaluate     # chain vs lab epochs, golden model, ~20 min
"""
import argparse
import json
import os
import sys
import time
from fractions import Fraction

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [os.path.join(REPO, "scripts", d) for d in ("live", "hardware", "preprocessing")]

CONT = os.path.join(REPO, "data_cache", "continuous")
OUT_DIR = os.path.join(REPO, "outputs", "arm_chain")
IN_LSB_EXP = 5            # input LSB 2^-5 uV
OUT_LSB_EXP = 10          # PL input LSB 2^-10 uV
COEF_Q = 28              # notch coefficients
FRAC = 6                  # extra fraction bits carried through the filters (2 bits of int64 margin)
HP_SHIFT = 11             # DC-removal pole 1 - 2^-11 -> fc = 1000 / (2 pi 2^11) = 0.078 Hz
CLAMP_UV = 4000           # notch input clamp, uV
PICK = ("Cz", "C3", "C4")
NOTCH_F0, NOTCH_BW = 50.0, 4.0   # Indian mains; narrow so the 30-45 Hz gamma band is kept
PER_DATASET = 3
EXCLUDED = {}   # ds005285 (no urevent table) is located by match_triggers like every dataset


# ------------------------------------------------------------------ filter design (shared with C)

def coefficients(fs=1000.0):
    """Notch (b0, b1, b2, a1, a2) as Q28 integers. `header` writes them into ps_app so C uses
    exactly these numbers."""
    from scipy.signal import iirnotch
    bn, an = iirnotch(NOTCH_F0, NOTCH_F0 / NOTCH_BW, fs)
    return tuple(int(round(v * (1 << COEF_Q))) for v in (bn[0], bn[1], bn[2], an[1], an[2]))


def div_round(v, d):
    """Round-half-up division by positive d: floor((v + d//2) / d). Works on ints and int64 arrays."""
    return (v + d // 2) // d


def run_chain(x24, chan_labels, eeg_labels, coef=None):
    """x24: int64 [n_ch, T] raw samples (LSB 2^-5 uV). eeg_labels: channels in the average.
    Returns int64 [3, T] PL samples (signed 20 bit, LSB 2^-10 uV), Cz/C3/C4 order."""
    coef = coef or coefficients()
    idx = [chan_labels.index(c) for c in eeg_labels]
    n = len(idx)
    s = np.zeros(x24.shape[1], np.int64)
    for i in idx:
        s += x24[i]
    out = np.empty((3, x24.shape[1]), np.int64)
    for k, ch in enumerate(PICK):
        r = n * x24[chan_labels.index(ch)].astype(np.int64) - s
        out[k] = channel_filter(r, n, coef)
    return out


def channel_filter(r, n, coef):
    """Steps 2-4 for one channel. Per-sample Python ints, the exact model of the C loop."""
    b0, b1, b2, a1, a2 = coef
    clamp = (CLAMP_UV << IN_LSB_EXP) * n << FRAC
    sh = OUT_LSB_EXP - IN_LSB_EXP
    den = n << FRAC
    lo, hi = -(1 << 19), (1 << 19) - 1
    rr = r.tolist()
    out = np.empty(len(rr), np.int64)
    d = rr[0] << FRAC                                         # DC estimate starts at the first sample
    u1 = u2 = v1 = v2 = 0
    half = 1 << (COEF_Q - 1)
    for t, x in enumerate(rr):
        X = x << FRAC
        d += (X - d) >> HP_SHIFT
        h = min(max(X - d, -clamp), clamp)
        acc = b0 * h + b1 * u1 + b2 * u2 - a1 * v1 - a2 * v2
        v0 = (acc + half) >> COEF_Q
        u2, u1, v2, v1 = u1, h, v1, v0
        o = ((v0 << sh) + den // 2) // den
        out[t] = lo if o < lo else hi if o > hi else o
    return out


class ArmChain:
    """Per-frame model of ps_app's chain, statement for statement (the C loop is a transcription).
    configure(n_total, avg_mask, picks) then step(frame_int24_list, trigger) -> 3 output samples."""

    def __init__(self, n_total, avg_idx, pick_idx, coef=None):
        self.coef = coef or coefficients()
        self.n_total, self.avg_idx, self.pick_idx = n_total, list(avg_idx), list(pick_idx)
        self.n = len(self.avg_idx)
        self.first = True
        self.d = [0, 0, 0]
        self.u1 = [0, 0, 0]; self.u2 = [0, 0, 0]; self.v1 = [0, 0, 0]; self.v2 = [0, 0, 0]
        self.hash = 2166136261
        self.frames = 0

    def step(self, frame):
        b0, b1, b2, a1, a2 = self.coef
        n = self.n
        s = 0
        for i in self.avg_idx:
            s += frame[i]
        clamp = (CLAMP_UV << IN_LSB_EXP) * n << FRAC
        den = n << FRAC
        out = []
        for k in range(3):
            X = (n * frame[self.pick_idx[k]] - s) << FRAC
            if self.first:
                self.d[k] = X
            self.d[k] += (X - self.d[k]) >> HP_SHIFT
            h = min(max(X - self.d[k], -clamp), clamp)
            acc = b0 * h + b1 * self.u1[k] + b2 * self.u2[k] - a1 * self.v1[k] - a2 * self.v2[k]
            v0 = (acc + (1 << (COEF_Q - 1))) >> COEF_Q
            self.u2[k], self.u1[k], self.v2[k], self.v1[k] = self.u1[k], h, self.v1[k], v0
            o = ((v0 << (OUT_LSB_EXP - IN_LSB_EXP)) + den // 2) // den
            o = max(-(1 << 19), min((1 << 19) - 1, o))
            out.append(o)
            self.hash = fnv1a32(self.hash, o & 0xFFFFFFFF)
        self.first = False
        self.frames += 1
        return out


def fnv1a32(h, word):
    """FNV-1a over the 4 little-endian bytes of a 32-bit word (C: same, in ps_app/main.c)."""
    for sh in (0, 8, 16, 24):
        h ^= (word >> sh) & 0xFF
        h = (h * 16777619) & 0xFFFFFFFF
    return h


def stream_hash(out):
    """Hash of a [3, T] chain output in frame order (Cz, C3, C4 per frame), as the ARM computes it."""
    h = 2166136261
    for t in range(out.shape[1]):
        for k in range(3):
            h = fnv1a32(h, int(out[k, t]) & 0xFFFFFFFF)
    return h


def header(args):
    """Write ps_app/arm_chain_coef.h from this module, so C and Python share every constant."""
    c = coefficients()
    path = os.path.join(REPO, "ps_app", "arm_chain_coef.h")
    with open(path, "w") as fh:
        fh.write("/* Generated by scripts/live/arm_chain.py header -- do not edit. */\n")
        fh.write("#ifndef ARM_CHAIN_COEF_H\n#define ARM_CHAIN_COEF_H\n")
        for name, v in (("IN_LSB_EXP", IN_LSB_EXP), ("OUT_LSB_EXP", OUT_LSB_EXP), ("COEF_Q", COEF_Q),
                        ("FRAC", FRAC), ("HP_SHIFT", HP_SHIFT), ("CLAMP_UV", CLAMP_UV)):
            fh.write(f"#define {name} {v}\n")
        for name, v in zip(("NB0", "NB1", "NB2", "NA1", "NA2"), c):
            fh.write(f"#define {name} ({v}LL)\n")
        fh.write(f"/* notch {NOTCH_F0} Hz, BW {NOTCH_BW} Hz; HP pole 1-2^-{HP_SHIFT} */\n#endif\n")
    print("wrote", path)


def ctest(args):
    """Build ps_app/arm_chain.c natively and check it equals this reference on whole recordings."""
    import subprocess
    import struct
    import tempfile
    tmp = tempfile.mkdtemp()
    exe = os.path.join(tmp, "test_chain_host")
    subprocess.run(["gcc", "-O2", "-Wall", "-Wextra", "-o", exe,
                    os.path.join(REPO, "ps_app", "test_chain_host.c"),
                    os.path.join(REPO, "ps_app", "arm_chain.c")], check=True)
    keys = [tuple(k.split("/")) for k in args.subjects if k.split("/")[0] not in EXCLUDED]
    allok = True
    for ds, sub in keys:
        x24, L, trig, rl = load_stream(ds, sub)
        eeg = [c for c in rl if c in L]
        avg = [L.index(c) for c in eeg]
        pick = [L.index(c) for c in PICK]
        hdr = struct.pack("<II", x24.shape[0], len(avg)) + bytes(avg) + bytes(pick) + \
            struct.pack("<I", x24.shape[1])
        raw = hdr + np.ascontiguousarray(x24.T.astype("<i4")).tobytes()
        res = subprocess.run([exe], input=raw, capture_output=True, check=True).stdout
        c_out = np.frombuffer(res[:-4], "<i4").reshape(-1, 3).T.astype(np.int64)
        c_hash = struct.unpack("<I", res[-4:])[0]
        ref = run_chain(x24, L, eeg)
        ok = np.array_equal(c_out, ref) and c_hash == stream_hash(ref)
        allok &= ok
        print(f"  {ds}/{sub}: {x24.shape[1]} frames x {x24.shape[0]} ch, C == Python: {ok} "
              f"(hash {c_hash:08x})", flush=True)
    sys.exit(0 if allok else 1)


def bounds_ok(n_max=64):
    """Worst-case magnitudes of every C int64 intermediate (asserted in the C header too)."""
    full = (1 << 23) * 2 * n_max                              # |R|
    X = full << FRAC
    clamp = (CLAMP_UV << IN_LSB_EXP) * n_max << FRAC
    c = coefficients()
    vmax = clamp * 4                                          # notch gain <= ~1; generous margin
    acc = sum(abs(v) for v in c[:3]) * clamp + sum(abs(v) for v in c[3:]) * vmax
    return {"X": X.bit_length(), "notch_acc": acc.bit_length(), "out_shift": (vmax << 5).bit_length()}


# ------------------------------------------------------------------ data: continuous recordings

def _eeglab(path):
    import scipy.io as sio
    m = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
    m = m["EEG"] if "EEG" in m else m
    return (lambda k: getattr(m, k)) if not isinstance(m, dict) else (lambda k: m[k])


def cont_paths(ds, sub):
    stem = os.path.join(CONT, ds, f"{sub}_session_merged")
    return stem + ".set", stem + ".fdt"


def subset():
    """PER_DATASET validation subjects per dataset with the smallest continuous files."""
    import urllib.request
    import val_split as vs
    from dataset_registry import REGISTRY
    out = []
    by_ds = {}
    for ds, sub in vs.validation_subjects():
        by_ds.setdefault(ds, []).append(sub)
    for ds, subs in sorted(by_ds.items()):
        sizes = []
        for sub in subs:
            url = (f"https://s3.amazonaws.com/openneuro.org/{ds}/derivatives/session_merged_data/"
                   f"{sub}_{REGISTRY[ds].task_label}.fdt")
            req = urllib.request.Request(url, method="HEAD")
            with urllib.request.urlopen(req, timeout=60) as resp:
                sizes.append((int(resp.headers["Content-Length"]), sub))
        out += [(ds, s) for _, s in sorted(sizes)[:PER_DATASET]]
    return sorted(out)


def download(args):
    from build_dataset import _download
    from dataset_registry import REGISTRY
    keys = subset()
    t0 = time.time()
    for i, (ds, sub) in enumerate(keys):
        base = (f"https://s3.amazonaws.com/openneuro.org/{ds}/derivatives/session_merged_data/"
                f"{sub}_{REGISTRY[ds].task_label}")
        for ext, dest in zip((".set", ".fdt"), cont_paths(ds, sub)):
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            _download(base + ext, dest)
        print(f"  {i + 1}/{len(keys)} {ds} {sub} ({time.time() - t0:.0f}s)", flush=True)
    os.makedirs(CONT, exist_ok=True)
    with open(os.path.join(CONT, "subset.json"), "w") as fh:
        json.dump(keys, fh)


def load_stream(ds, sub):
    """Raw continuous recording as the amplifier would stream it at 1 kHz: int24 [n_ch, T] at
    2^-5 uV, channel labels, and the 1-based trigger samples + epoch numbers of the lab's kept
    (rated) trials, taken from the rerefer file's urevent latencies (already on the 1 kHz grid)."""
    from scipy.signal import resample_poly
    import ica_cleaning as ic
    sp, fp = cont_paths(ds, sub)
    g = _eeglab(sp)
    nb, pn, fs = int(g("nbchan")), int(g("pnts")), float(g("srate"))
    x = np.fromfile(fp, "<f4").reshape((nb, pn), order="F")    # float32: x * 32 is exact
    labels = [ic.canonical(c.labels) for c in np.atleast_1d(g("chanlocs"))]
    if abs(fs - 1000.0) > 1e-9:
        r = Fraction(1000, int(round(fs))).limit_denominator(1000)
        x = resample_poly(x.astype(np.float64), r.numerator, r.denominator, axis=1)
    # int32 holds int24 exactly; kept narrow so 7-million-frame recordings fit in memory
    x24 = np.clip(np.round(x * (1 << IN_LSB_EXP)), -(1 << 23), (1 << 23) - 1).astype(np.int32)
    del x
    gr = _eeglab(os.path.join(REPO, "data_cache", ds, f"{sub}_rerefer.set"))
    rr_labels = [ic.canonical(c.labels) for c in np.atleast_1d(gr("chanlocs"))]
    cand = sorted({int(round((float(e.latency) - 1) * 1000.0 / fs)) for e in np.atleast_1d(g("event"))
                   if str(e.type).strip().lower() not in ("boundary",)})
    trig = match_triggers(ds, sub, x24, labels, rr_labels, cand)
    return x24, labels, trig, rr_labels


MATCH_CH = ("Cz", "C3", "C4", "Fz", "Pz", "FCz", "CPz", "F3", "F4", "P3", "P4")
MATCH_MIN_R = float(os.environ.get("ARM_MATCH_MIN_R", "0.6"))   # sensitivity runs override this
MATCH_MARGIN = 0.1


def match_triggers(ds, sub, x24, labels, rr_labels, cand):
    """Locate each of the lab's kept epochs in the raw stream FROM THE DATA, because the stored
    event latencies drift away from the published continuous file part-way through many recordings
    (checked: early trials align at lag 0 with r > 0.9, later ones are off by thousands of samples).

    For each rerefer epoch, every stimulus/event marker of the continuous file is a candidate onset.
    The raw stream (average reference over the lab's channel set, 1-30 Hz zero-phase, on up to 11
    central channels) is cut at each candidate and correlated with the lab epoch (same channels,
    same band). The best candidate is accepted only if r >= MATCH_MIN_R and it beats the runner-up
    by MATCH_MARGIN; otherwise the epoch is left out (counted by the caller). EEG only: labels and
    predictions are never used. Returns {epoch number (1-based): 0-based... 1-based onset sample}."""
    from scipy.signal import butter, sosfiltfilt
    import ica_cleaning as ic
    rr = ic.load_eeglab(os.path.join(REPO, "data_cache", ds, f"{sub}_rerefer.set"))
    from dataset_registry import REGISTRY
    onset = int(round(REGISTRY[ds].pre_stim_s * 1000))
    chs = [c for c in MATCH_CH if c in labels and c in rr["labels"]]
    avg_idx = [labels.index(c) for c in rr_labels if c in labels]
    sos = butter(4, [1 / 500, 30 / 500], "bandpass", output="sos")
    mean = np.zeros(x24.shape[1], np.float64)
    for i in avg_idx:
        mean += x24[i]
    mean /= len(avg_idx)
    stream = np.stack([sosfiltfilt(sos, x24[labels.index(c)] - mean) / (1 << IN_LSB_EXP) for c in chs])
    lab = sosfiltfilt(sos, rr["data"][[rr["labels"].index(c) for c in chs]], axis=1)   # [ch, 3000, trials]
    n = lab.shape[1]
    good = [c for c in cand if c - onset >= 0 and c - onset + n <= stream.shape[1]]
    segs = np.stack([stream[:, c - onset:c - onset + n] for c in good], axis=0)        # [cand, ch, n]
    segs = segs.reshape(len(good), -1)
    segs = (segs - segs.mean(1, keepdims=True)) / (segs.std(1, keepdims=True) + 1e-9)
    trig, stats = {}, {"epochs": lab.shape[2], "matched": 0}
    for k in range(lab.shape[2]):
        v = lab[:, :, k].reshape(-1)
        v = (v - v.mean()) / (v.std() + 1e-9)
        r = segs @ v / v.size
        order = np.argsort(r)[::-1]
        best, second = r[order[0]], (r[order[1]] if len(order) > 1 else -1.0)
        if best >= MATCH_MIN_R and best - second >= MATCH_MARGIN:
            trig[k + 1] = good[order[0]] + 1                # 1-based, as EEGLAB latencies
            stats["matched"] += 1
    MATCH_STATS[f"{ds}/{sub}"] = stats
    return trig


MATCH_STATS = {}



# ------------------------------------------------------------------ evaluation

def _eval_subject(key):
    import hw_common as hc
    import hw_golden as hg
    import val_split as vs
    ds, sub = key
    model = hc.load_model()
    _, tables = hg.coef_rom()
    data, onset, epochs, labels_cls = vs.load_validation_subject(ds, sub)
    x24, labels, trig, rr_labels = load_stream(ds, sub)
    eeg = [c for c in rr_labels if c in labels]          # the lab's average used its channel set
    out = run_chain(x24, labels, eeg)
    keep, wins = [], []
    for k, ep in enumerate(np.asarray(epochs)):
        if int(ep) not in trig:                            # not located in the raw stream
            continue
        t = trig[int(ep)] - 1                              # 0-based trigger sample
        if t - 1000 >= 0 and t + 2000 <= out.shape[1]:
            keep.append(k)
            wins.append(out[:, t - 1000:t + 2000])
    if not wins:                                           # nothing located (e.g. ds005285)
        e = np.array([], np.int64)
        return dict(dataset=np.array([], str), label=e, cls_arm=e, cls_lab=e, reject=np.array([], bool),
                    n_ch_avg=len(eeg), saturated_fraction=0.0, key=f"{ds}/{sub}",
                    dropped=int(len(epochs)), unmatched=int(sum(int(x) not in trig for x in epochs)))
    win = np.stack(wins, axis=2)
    res_arm = hg.golden(win, 1000, model, tables)
    res_lab = hg.golden(hg.quantize_input(data[:, :, keep]), onset, model, tables)
    rej = (np.abs(win[:, 500:2000, :]) > (100 << OUT_LSB_EXP)).any(axis=(0, 1))
    sat = float((np.abs(win) >= (1 << 19) - 1).mean())
    return dict(dataset=np.array([ds] * len(keep)), label=labels_cls[keep],
                cls_arm=np.array([r["cls"] for r in res_arm]), cls_lab=np.array([r["cls"] for r in res_lab]),
                reject=rej, n_ch_avg=len(eeg), saturated_fraction=sat, key=f"{ds}/{sub}",
                dropped=int(len(epochs) - len(keep)), unmatched=int(sum(int(e) not in trig for e in epochs)))


def evaluate(args):
    from multiprocessing import Pool
    import winning_config as wc
    with open(os.path.join(CONT, "subset.json")) as fh:
        keys = [tuple(k) for k in json.load(fh) if k[0] not in EXCLUDED]
    import pickle
    tag = "" if MATCH_MIN_R == 0.6 else f"_r{MATCH_MIN_R:g}"
    cache = os.path.join(OUT_DIR, "cache" + tag)
    os.makedirs(cache, exist_ok=True)
    cpath = lambda k: os.path.join(cache, f"{k[0]}_{k[1]}.pkl")       # noqa: E731
    todo = [k for k in keys if not os.path.exists(cpath(k))]
    print(f"  {len(keys) - len(todo)} subjects cached, {len(todo)} to run", flush=True)
    t0 = time.time()
    with Pool(args.workers, maxtasksperchild=1) as pool:      # noqa: SIM117
        for i, p in enumerate(pool.imap_unordered(_eval_subject, todo)):
            with open(cpath(p["key"].split("/")), "wb") as fh:          # resumable across restarts
                pickle.dump(p, fh)
            print(f"  {i + 1}/{len(todo)} {p['key']} ({time.time() - t0:.0f}s)", flush=True)
    parts = []
    for k in keys:
        with open(cpath(k), "rb") as fh:
            parts.append(pickle.load(fh))
    cat = lambda k: np.concatenate([p[k] for p in parts])       # noqa: E731
    y, d, ca, cl, rej = cat("label"), cat("dataset"), cat("cls_arm"), cat("cls_lab"), cat("reject")
    res = {
        "subjects": len(parts), "subjects_with_trials": sum(p["label"].size > 0 for p in parts),
        "trials": int(y.size),
        "located_per_subject": {p["key"]: f"{p['label'].size}/{p['label'].size + p['dropped']}" for p in parts},
        "trials_not_located_in_raw_stream": int(sum(p.get("unmatched", 0) for p in parts)),
        "trials_dropped_total": int(sum(p["dropped"] for p in parts)),
        "trial_location": f"data match, r >= {MATCH_MIN_R}, margin {MATCH_MARGIN} (match_triggers)",
        "dataset_macro": {"lab_epochs_golden": wc.dataset_macro(y, cl, d)[0],
                          "arm_chain_golden": wc.dataset_macro(y, ca, d)[0],
                          "arm_chain_golden_after_reject": wc.dataset_macro(y[~rej], ca[~rej], d[~rej])[0]},
        "same_class_arm_vs_lab": float((ca == cl).mean()),
        "reject_fraction": float(rej.mean()),
        "max_saturated_fraction": max(p["saturated_fraction"] for p in parts),
        "chain": {"hp": f"pole 1-2^-{HP_SHIFT} (0.078 Hz)", "notch_f0_hz": NOTCH_F0,
                  "notch_bw_hz": NOTCH_BW, "clamp_uV": CLAMP_UV, "in_lsb": f"2^-{IN_LSB_EXP} uV",
                  "coef_q": COEF_Q, "frac": FRAC},
        "subset": [p["key"] for p in parts],
        "excluded_datasets": EXCLUDED,
    }
    print(json.dumps({k: v for k, v in res.items() if k != "subset"}, indent=2))
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, f"arm_chain_eval{tag}.json"), "w") as fh:
        json.dump(res, fh, indent=2)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("download")
    sp.add_parser("header")
    c = sp.add_parser("ctest")
    c.add_argument("subjects", nargs="+", help="ds/sub keys with continuous recordings downloaded")
    e = sp.add_parser("evaluate")
    e.add_argument("--workers", type=int, default=9)
    a = ap.parse_args()
    {"download": download, "evaluate": evaluate, "header": header, "ctest": ctest}[a.cmd](a)


if __name__ == "__main__":
    main()
