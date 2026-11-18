#!/usr/bin/env python3
"""Live-paced replay demo (PLAN Phase 4, option 3): held-out EEG trials streamed to the board at
the real 1 kHz sample rate, with the live state on screen.

    .venv/bin/python scripts/hardware/hil_live.py --port /dev/ttyUSB1            # 10 trials
    .venv/bin/python scripts/hardware/hil_live.py --port /dev/ttyUSB1 --trials 30 --seed 3
    .venv/bin/python scripts/hardware/hil_live.py --selftest --trials 3          # no board

Same UART protocol as hil_host.py (ps_app/main.c). Each trial is 3,000 samples (1 s before the
stimulus, 2 s after), sent in 10-sample bursts on an absolute 1 ms-per-sample schedule so the
rate cannot drift. Screen: STREAMING (progress, stimulus marker), WAITING (for DONE), RESULT
(board class, true rating class, golden check, running tally).

Trials come from the full-set archive (outputs/hil_fullset/hil_fullset.npz, built by
`hil_fullset.py prepare`; every trial has a true rating class and expected golden outputs). With
--source sim, the 10 committed vectors in sim/ are used instead (true class shown as "?").
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import hil_host as hh       # noqa: E402
import hil_fullset as hf    # noqa: E402

NAMES = ["Low", "Moderate", "High", "?"]
FS = 1000.0
BURST = 10
BAR = 50


def load_trials(args):
    if args.source == "sim":
        vec = hh.load_vectors(hh.Path(args.vectors))
        trials = []
        for e in range(vec["n"]):
            trials.append(dict(
                words=vec["raw"][e * hh.N_SAMPLES:(e + 1) * hh.N_SAMPLES],
                cls=vec["cls"][e], logits=vec["logit"][e * 3:e * 3 + 3],
                q=vec["q"][e * 16:e * 16 + 16], label=3, tag=f"sim epoch {e}"))
        return trials[:args.trials], dict(vec=vec)
    z = np.load(args.archive)
    z = {k: z[k] for k in z.files}
    rng = np.random.default_rng(args.seed)
    pick = rng.choice(len(z["cls"]), size=min(args.trials, len(z["cls"])), replace=False)
    trials = [dict(words=hf.pack_words(z["x"][i]), cls=int(z["cls"][i]),
                   logits=[int(v) for v in z["logits"][i]], q=[int(v) for v in z["q"][i]],
                   label=int(z["label"][i]),
                   tag=f"{z['dataset'][i]} {z['subject'][i]} epoch {z['epoch'][i]}")
              for i in pick]
    return trials, dict(z=z)


def stream_paced(b: hh.Board, words, show):
    """Send one epoch at 1 kHz on an absolute schedule. Returns measured samples/s."""
    t0 = time.perf_counter()
    for start in range(0, len(words), BURST):
        due = t0 + start / FS
        lag = due - time.perf_counter()
        if lag > 0:
            time.sleep(lag)
        chunk = words[start:start + BURST]
        buf = bytearray()
        for n, w in enumerate(chunk, start):
            buf.append(ord("S"))
            for c in range(3):
                buf += (hh.sx((w >> (20 * c)) & 0xFFFFF, 20) & 0xFFFFFF).to_bytes(3, "little")
            buf.append(1 if n == hh.TRIG_AT else 0)
        b.s.write(bytes(buf))
        if start % 100 == 0:
            show(start)
        t_last = time.perf_counter()
    b.s.flush()
    # Rate between the first and the last burst: (N - BURST) samples were released over that span
    # (nominally (N - BURST) ms), so this is the true sample clock, not counting the final burst.
    elapsed = t_last - t0
    return (len(words) - BURST) / max(elapsed, 1e-9), elapsed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="/dev/ttyUSB1")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--selftest", action="store_true", help="fake board, no hardware")
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--source", choices=["archive", "sim"], default="archive")
    ap.add_argument("--archive", default=hf.ARCHIVE)
    ap.add_argument("--vectors", default=os.path.join(hf.REPO, "sim"))
    a = ap.parse_args()
    if a.source == "archive" and not os.path.exists(a.archive):
        print(f"{a.archive} not found; run hil_fullset.py prepare, or use --source sim")
        sys.exit(2)

    trials, src = load_trials(a)
    if a.selftest:
        if a.source == "sim":
            ser = hh.FakeSerial(src["vec"])
        else:
            ser = hh.FakeSerial(responder=hf.golden_responder(src["z"], 0))
    else:
        import serial
        ser = serial.Serial(a.port, a.baud, timeout=2.0)
    b = hh.Board(ser)
    if not b.ping():
        sys.exit("no PAIN reply from the PS app (is it running? right port/baud?)")
    if b.rd(hh.R_ID) != hh.ID_VALUE:
        sys.exit("pain_axi ID register mismatch (bitstream not loaded?)")

    tty = sys.stdout.isatty()
    tally = dict(n=0, correct=0, exact=0)
    conf = np.zeros((3, 3), int)
    rates = []
    print(f"Live-paced replay: {len(trials)} held-out trials at {FS:.0f} samples/s"
          + ("  [SELFTEST: fake board]" if a.selftest else f"  [{a.port}]"))
    for k, t in enumerate(trials):
        head = f"[{k + 1}/{len(trials)}] {t['tag']}"

        def show(n):
            fill = int(BAR * n / hh.N_SAMPLES)
            mark = int(BAR * hh.TRIG_AT / hh.N_SAMPLES)
            bar = "".join("|" if i == mark else ("#" if i < fill else ".") for i in range(BAR))
            phase = "pre-stimulus " if n < hh.TRIG_AT else "post-stimulus"
            line = f"{head}  STREAMING {phase} [{bar}] {n / FS:4.1f}/3.0 s"
            print(("\r" + line) if tty else line, end="" if tty else "\n", flush=True)

        b.wr(hh.R_CTRL, 1)
        time.sleep(0.01)
        rate, elapsed = stream_paced(b, t["words"], show)
        rates.append(rate)
        w0 = time.perf_counter()
        msg = f"{head}  WAITING for result ..."
        print(("\r" + msg + " " * 30) if tty else msg, end="" if tty else "\n", flush=True)
        st = hh.wait_done(b)
        r = hh.read_result(b)
        wait_ms = (time.perf_counter() - w0) * 1e3
        errs = hh.compare(r, t["cls"], t["logits"], t["q"])
        tally["n"] += 1
        tally["exact"] += not errs
        if t["label"] < 3:
            tally["correct"] += r["cls"] == t["label"]
            conf[t["label"], r["cls"]] += 1
        acc = (f"{tally['correct']}/{tally['n']} correct" if t["label"] < 3 else "true class unknown")
        line = (f"{head}  RESULT board={NAMES[r['cls']]:<8} true={NAMES[t['label']]:<8} "
                f"golden={'match' if not errs else 'MISMATCH'}  {rate:6.1f} samples/s  "
                f"wait {wait_ms:5.1f} ms  lat {r['lat'] / hh.F_CLK_HZ * 1e3:.1f} ms  | {acc}, "
                f"{tally['exact']}/{tally['n']} bit-exact")
        print(("\r" + line) if tty else line, flush=True)
        if errs:
            print("    " + "; ".join(errs))
    print(f"pacing: mean {np.mean(rates):.1f} samples/s (min {min(rates):.1f}, max {max(rates):.1f})")
    if conf.sum():
        print("confusion (rows true Low/Moderate/High, cols board):")
        for i in range(3):
            print(f"  {NAMES[i]:<8} " + " ".join(f"{v:4d}" for v in conf[i]))
    ok = tally["exact"] == tally["n"]
    print(("PASS" if ok else "FAIL") + f": {tally['exact']}/{tally['n']} bit-exact"
          + (" (SELFTEST: fake board)" if a.selftest else ""))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
