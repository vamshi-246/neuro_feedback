#!/usr/bin/env python3
"""Full validation-set hardware-in-the-loop run (PLAN Phase 4, T1).

Streams every validation trial (5,722 trials, 136 unseen subjects) through the board over
the hil_host.py UART protocol, checks class, 3 logits and 16 codes of each against the
bit-exact golden model, and reports dataset-macro balanced accuracy at the end.

    # once (needs data_cache/; ~1 h on 4 cores): precompute stream + expected outputs
    .venv/bin/python scripts/hardware/hil_fullset.py prepare
    # board day
    .venv/bin/python scripts/hardware/hil_fullset.py run --port /dev/ttyUSB1
    # no board: fake PS+PL that runs hw_golden.golden() on the bytes it receives
    .venv/bin/python scripts/hardware/hil_fullset.py run --selftest [--limit 200]

Archive: outputs/hil_fullset/hil_fullset.npz (gitignored, ~200 MB). Summary JSON next to it.

The board's epoch window. The bitstream is built with PRE = 1000: on a trigger the core keeps
1,000 samples before and 2,000 after. Seven datasets have the stimulus at sample 1000 of their
3,000-sample epochs, so the board sees exactly the epoch evaluate_golden.py scores. ds005286 and
ds005291 put the stimulus at sample 1100 (pre_stim_s = 1.1), so a 1 s / 2 s window needs 100
samples past the end of the recorded epoch; they are padded by holding the last sample. Expected
outputs are golden() on exactly the padded window the board receives, so bit-exactness is still
checked on every trial; the classes of those trials can differ from the native-epoch golden, and
both accuracies are reported (native = evaluate_golden.py's number).
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import hil_host as hh    # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO, "scripts", "preprocessing"))   # winning_config, val_split deps
ARCHIVE = os.path.join(REPO, "outputs", "hil_fullset", "hil_fullset.npz")
N, TRIG = hh.N_SAMPLES, hh.TRIG_AT


def board_window(x, onset):
    """x: int [3, samples, trials] (already quantized). The 3,000 samples the PRE=1000 core
    buffers around a trigger at `onset`, padded by holding the last sample if the epoch ends early.
    Returns (window [3, 3000, trials], number of padded samples)."""
    start, stop = onset - TRIG, onset - TRIG + N
    if start < 0:
        raise ValueError(f"onset {onset} leaves fewer than {TRIG} pre-trigger samples")
    w = x[:, start:min(stop, x.shape[1]), :]
    pad = N - w.shape[1]
    if pad:
        w = np.concatenate([w, np.repeat(w[:, -1:, :], pad, axis=1)], axis=1)
    return w, pad


def _prepare_subject(key):
    import hw_common as hc
    import hw_golden as hg
    import val_split as vs
    ds, sub = key
    model = hc.load_model()
    _, tables = hg.coef_rom()
    data, onset, epochs, labels = vs.load_validation_subject(ds, sub)
    if data.shape[2] == 0:
        return None
    x = hg.quantize_input(data)
    win, pad = board_window(x, onset)
    res = hg.golden(win, TRIG, model, tables)
    if onset == TRIG and pad == 0:
        native = [r["cls"] for r in res]               # identical input, identical result
    else:
        native = [r["cls"] for r in hg.golden(x, onset, model, tables)]
    n = data.shape[2]
    return dict(
        x=np.transpose(win, (2, 0, 1)).astype(np.int32),
        cls=np.array([r["cls"] for r in res], np.int8),
        logits=np.array([r["logits"] for r in res], np.int64),
        q=np.array([r["q"] for r in res], np.uint8),
        cls_native=np.array(native, np.int8),
        label=labels.astype(np.int8),
        dataset=np.array([ds] * n), subject=np.array([sub] * n),
        epoch=epochs.astype(np.int32), onset=np.full(n, onset, np.int32),
        pad=np.full(n, pad, np.int16))


def prepare(args):
    import val_split as vs
    subjects = vs.validation_subjects()
    if args.limit_subjects:
        subjects = subjects[:args.limit_subjects]
    parts, t0 = [], time.time()
    with Pool(args.workers) as pool:
        for i, part in enumerate(pool.imap(_prepare_subject, subjects)):
            if part is not None:
                parts.append(part)
            print(f"  [{i + 1}/{len(subjects)}] {subjects[i][0]} {subjects[i][1]}: "
                  f"{0 if part is None else len(part['cls'])} trials ({time.time() - t0:.0f}s)",
                  flush=True)
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    out["split_source"] = np.array(vs.SPLIT_SOURCE)
    os.makedirs(os.path.dirname(args.archive), exist_ok=True)
    np.savez_compressed(args.archive, **out)
    print(f"{len(out['cls'])} trials, {len(parts)} subjects -> {args.archive}")


def pack_words(x):
    """x: int [3, 3000] -> list of 60-bit words {C4, C3, Cz}, the ep_raw.mem format."""
    m = 0xFFFFF
    x = x.astype(np.int64)
    w = (x[0] & m) | ((x[1] & m) << 20) | ((x[2] & m) << 40)
    return [int(v) for v in w]


def unpack_words(words):
    a = np.array(words, dtype=np.int64)
    x = np.stack([(a >> (20 * c)) & 0xFFFFF for c in range(3)])
    return np.where(x & 0x80000, x - (1 << 20), x)


def golden_responder(z, live_golden):
    """Fake-board PL. Decodes the samples actually received over the 'UART', checks they equal a
    whole archived board window, and answers with that trial's precomputed golden result. For the
    first `live_golden` trials it instead runs hw_golden.golden() on the received samples (about
    40 s per single trial, since the integer filter is only fast when batched)."""
    import hw_common as hc
    import hw_golden as hg
    model = hc.load_model()
    _, tables = hg.coef_rom()
    x = z["x"]
    by_first = {}
    for i in range(len(x)):
        by_first.setdefault(tuple(x[i, :, 0].tolist()), []).append(i)
    state = {"live": live_golden}

    def respond(samples):
        rx = unpack_words(samples)
        if state["live"] > 0:
            state["live"] -= 1
            r = hg.golden(rx[:, :, None], TRIG, model, tables)[0]
            return r["cls"], r["logits"], r["q"]
        for i in by_first.get(tuple(rx[:, 0].tolist()), []):
            if np.array_equal(x[i], rx):
                return int(z["cls"][i]), [int(v) for v in z["logits"][i]], [int(v) for v in z["q"][i]]
        return 3, [0, 0, 0], [0] * 16                   # garbage window: guaranteed mismatch
    return respond


def macro(y, p, d):
    import winning_config as wc
    return wc.dataset_macro(y, p, d)[0]


def run(args):
    z = np.load(args.archive)
    n_all = len(z["cls"])
    idx = np.arange(n_all)
    if args.limit:
        # spread the subset over every dataset rather than taking the first subjects
        idx = np.unique(np.linspace(0, n_all - 1, args.limit).round().astype(int))
    z = {k: z[k] for k in z.files}                      # load once; npz access is lazy
    x, cls, logits, q = z["x"], z["cls"], z["logits"], z["q"]
    label, dataset, cls_native = z["label"], z["dataset"], z["cls_native"]

    if args.selftest:
        ser = hh.FakeSerial(responder=golden_responder(z, args.live_golden))
    else:
        import serial
        ser = serial.Serial(args.port, args.baud, timeout=2.0)
    b = hh.Board(ser)
    if not b.ping():
        sys.exit("no PAIN reply from the PS app (is it running? right port/baud?)")
    if b.rd(hh.R_ID) != hh.ID_VALUE:
        sys.exit("pain_axi ID register mismatch (bitstream not loaded?)")

    got = np.full(n_all, -1, np.int8)
    lat, nfail, t0 = [], 0, time.time()
    fails = []
    for k, i in enumerate(idx):
        r = hh.run_words(b, pack_words(x[i]))
        errs = hh.compare(r, int(cls[i]), [int(v) for v in logits[i]], [int(v) for v in q[i]])
        got[i] = r["cls"]
        lat.append(r["lat"])
        if errs:
            nfail += 1
            fails.append({"trial": int(i), "errs": errs})
            print(f"  trial {i} ({dataset[i]} {z['subject'][i]} ep {z['epoch'][i]}): FAIL "
                  + "; ".join(errs), flush=True)
        if (k + 1) % 100 == 0 or k + 1 == len(idx):
            el = time.time() - t0
            print(f"  {k + 1}/{len(idx)} trials, {nfail} mismatches, {el:.0f}s "
                  f"({el / (k + 1):.2f} s/trial)", flush=True)

    sel = idx
    out = args.out or os.path.join(os.path.dirname(args.archive),
                                   "hil_fullset_selftest.json" if args.selftest
                                   else "hil_fullset_board.json")
    # raw per-trial board classes first, so a failure in the summary cannot lose the run
    np.savez(out.replace(".json", "_raw.npz"), trial=sel, board_cls=got[sel],
             latency=np.array(lat), mismatched=np.array([f["trial"] for f in fails], int))
    summary = {
        "mode": (f"selftest (fake board; hw_golden recomputed from received bytes on the first "
                 f"{args.live_golden} trials, exact-window lookup of golden on the rest)")
                if args.selftest
                else f"board ({args.port} @ {args.baud})",
        "trials": int(len(sel)),
        "subjects": int(len({(d, s) for d, s in zip(dataset[sel], z["subject"][sel])})),
        "bit_exact_trials": int(len(sel) - nfail),
        "mismatched_trials": int(nfail),
        "dataset_macro_board": macro(label[sel], got[sel], dataset[sel]),
        "dataset_macro_expected_board_window": macro(label[sel], cls[sel], dataset[sel]),
        "dataset_macro_native_epoch_golden": macro(label[sel], cls_native[sel], dataset[sel]),
        "padded_trials": int((z["pad"][sel] > 0).sum()),
        "padded_trials_class_changed_vs_native": int((cls[sel] != cls_native[sel]).sum()),
        "latency_cycles_min_max": [int(min(lat)), int(max(lat))],
        "wall_s": round(time.time() - t0, 1),
        "split_source": str(z["split_source"]),
        "first_failures": fails[:20],
    }
    print(json.dumps({k: v for k, v in summary.items() if k != "first_failures"}, indent=2))
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(("PASS" if nfail == 0 else "FAIL") + f": {len(sel) - nfail}/{len(sel)} trials bit-exact"
          + (" (SELFTEST: fake board)" if args.selftest else " on the board") + f"; summary -> {out}")
    sys.exit(0 if nfail == 0 else 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("prepare")
    p.add_argument("--archive", default=ARCHIVE)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit-subjects", type=int, default=0)
    r = sp.add_parser("run")
    r.add_argument("--archive", default=ARCHIVE)
    r.add_argument("--port", default="/dev/ttyUSB1")
    r.add_argument("--baud", type=int, default=921600)
    r.add_argument("--selftest", action="store_true")
    r.add_argument("--limit", type=int, default=0, help="only N trials, spread over the set")
    r.add_argument("--out", default="")
    r.add_argument("--live-golden", type=int, default=3,
                   help="selftest: recompute golden from the received bytes for the first N trials")
    a = ap.parse_args()
    prepare(a) if a.cmd == "prepare" else run(a)


if __name__ == "__main__":
    main()
