#!/usr/bin/env python3
"""Stream a raw continuous EEG recording to the board, with the preprocessing on the ARM.

    laptop (this script: only forwards raw amplifier frames) --UART 4 Mbaud--> PS (ARM chain,
    ps_app/arm_chain.c) --AXI--> PL classifier

The recording stands in for the lab amplifier: every channel, resampled to 1 kHz, int24 at 2^-5 uV,
unfiltered and unreferenced. Triggers are placed at the lab's rated trials. Checks, all exact:
  * every board result (class, 3 logits, 16 codes) == golden model on the Python chain's output;
  * the ARM's hash over every sample it sent to the PL == Python reference (scripts/live/arm_chain.py);
  * reject flags == Python reference; no UART overruns.

    .venv/bin/python scripts/live/arm_stream.py --port /dev/ttyUSB1 --subject ds005284/sub-001
    .venv/bin/python scripts/live/arm_stream.py --port /dev/ttyUSB1 --subject ds005284/sub-001 --paced
    .venv/bin/python scripts/live/arm_stream.py --selftest --subject ds005284/sub-001 --trials 3
"""
import argparse
import json
import os
import struct
import sys
import time

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [os.path.join(REPO, "scripts", d) for d in ("live", "hardware", "preprocessing")]

import arm_chain as ac      # noqa: E402

PRE, POST = 1000, 2000
NAMES = ["Low", "Moderate", "High"]
REC_LEN = 41


def sx(v, bits):
    return v - (1 << bits) if v & (1 << (bits - 1)) else v


def frames_bytes(x24, trig_set):
    """'F' + trigger byte + n x int24 LE per frame, as one bytes object per frame."""
    n_ch, T = x24.shape
    b = np.ascontiguousarray(x24.T.astype("<i4")).view(np.uint8).reshape(T, n_ch, 4)[:, :, :3].reshape(T, 3 * n_ch)
    head = np.zeros((T, 2), np.uint8)
    head[:, 0] = ord("F")
    for t in trig_set:
        head[t, 1] = 1
    return np.concatenate([head, b], axis=1)


class Link:
    def __init__(self, ser):
        self.s = ser

    def cmd(self, payload, nreply=0):
        self.s.write(payload)
        if nreply:
            out = self.s.read(nreply)
            if len(out) != nreply:
                raise TimeoutError(f"short reply to {payload[:1]!r}: {len(out)}/{nreply} bytes")
            return out
        return b""

    def ping(self):
        self.s.reset_input_buffer()
        return self.cmd(b"P", 4) == b"PAIN"

    def poll_results(self):
        out = []
        while True:
            n = self.cmd(b"Q", 1)[0]
            if n == 0:
                return out
            rec = self.s.read(REC_LEN)
            if len(rec) != REC_LEN:
                raise TimeoutError("short result record")
            cls, rej = rec[0], rec[1]
            logits = []
            for k in range(3):
                lo, hi = struct.unpack_from("<IB", rec, 2 + 5 * k)
                logits.append(sx((hi << 32) | lo, 40))
            codes = list(rec[17:33])
            lat, trig = struct.unpack_from("<II", rec, 33)
            out.append(dict(cls=cls, reject=rej, logits=logits, codes=codes, latency=lat, trig_frame=trig))


# ------------------------------------------------------------------ fake board (selftest)

class FakeBoard:
    """PS + PL stand-in: ArmChain (the reference the C code was checked against) feeding a PL model
    that runs hw_golden on the 3 s window once 2,000 samples have followed a trigger."""

    def __init__(self):
        import hw_common as hc
        import hw_golden as hg
        self.hg, self.model = hg, hc.load_model()
        _, self.tables = hg.coef_rom()
        self.rx, self.tx = bytearray(), bytearray()
        self.chain = None
        self.out = []
        self.pending, self.results = [], []
        self.ring_max = []
        self.baudrate = 921600

    def reset_input_buffer(self):
        self.tx.clear()

    def flush(self):
        pass

    def read(self, n):
        out, self.tx = bytes(self.tx[:n]), self.tx[n:]
        return out

    def write(self, data):
        self.rx += data
        self._parse()

    def _parse(self):
        b = self.rx
        while b:
            c = b[0]
            if c == ord("P"):
                self.tx += b"PAIN"; del b[:1]
            elif c == ord("B"):
                if len(b) < 5: return
                self.tx += b"OK"; del b[:5]
            elif c == ord("W"):
                if len(b) < 6: return
                del b[:6]
            elif c == ord("R"):
                if len(b) < 2: return
                self.tx += struct.pack("<I", 0x50414E01 if b[1] == 1 else 0); del b[:2]
            elif c == ord("C"):
                if len(b) < 3 or len(b) < 3 + b[2] + 3: return
                n_tot, n_avg = b[1], b[2]
                avg = list(b[3:3 + n_avg]); pick = list(b[3 + n_avg:6 + n_avg])
                self.chain = ac.ArmChain(n_tot, avg, pick)
                self.out, self.pending, self.results = [], [], []
                del b[:6 + n_avg]
            elif c == ord("F"):
                n = self.chain.n_total
                if len(b) < 2 + 3 * n: return
                trig = b[1] & 1
                raw = np.frombuffer(bytes(b[2:2 + 3 * n]), np.uint8).reshape(n, 3)
                v = raw[:, 0].astype(np.int64) | (raw[:, 1].astype(np.int64) << 8) | (raw[:, 2].astype(np.int64) << 16)
                v = np.where(v & 0x800000, v - (1 << 24), v)
                del b[:2 + 3 * n]
                self._frame(v.tolist(), trig)
            elif c == ord("Q"):
                del b[:1]
                self.tx.append(len(self.results))
                if self.results:
                    r = self.results.pop(0)
                    rec = bytes([r["cls"], r["reject"]])
                    for L in r["logits"]:
                        u = L & ((1 << 40) - 1)
                        rec += struct.pack("<IB", u & 0xFFFFFFFF, u >> 32)
                    rec += bytes(r["codes"]) + struct.pack("<II", 2305000, r["trig_frame"])
                    self.tx += rec
            elif c == ord("H"):
                del b[:1]
                self.tx += struct.pack("<IIII", self.chain.hash, self.chain.frames, 0, 0)
            else:
                del b[:1]

    def _frame(self, frame, trig):
        o = self.chain.step(frame)
        self.out.append(o)
        t = len(self.out) - 1
        if trig:
            self.pending.append(t)
        for tt in list(self.pending):
            if t == tt + POST - 1:
                self.pending.remove(tt)
                w = np.array(self.out[tt - PRE:tt + POST]).T[:, :, None]
                r = self.hg.golden(w, PRE, self.model, self.tables)[0]
                rej = int((np.abs(w[:, PRE - 500:PRE + 1000]) > (100 << 10)).any())
                self.results.append(dict(cls=r["cls"], logits=r["logits"], codes=r["q"], reject=rej,
                                         trig_frame=tt))


# ------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="/dev/ttyUSB1")
    ap.add_argument("--baud", type=int, default=4000000)
    ap.add_argument("--subject", required=True, help="ds/sub with a downloaded continuous recording")
    ap.add_argument("--trials", type=int, default=0, help="only the first N rated trials")
    ap.add_argument("--lead", type=float, default=20.0, help="seconds streamed before the first trigger")
    ap.add_argument("--paced", action="store_true", help="real-time 1 kHz instead of link speed")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    import hw_common as hc
    import hw_golden as hg
    import val_split as vs
    ds, sub = a.subject.split("/")
    x24, labels, trig, rr_labels = ac.load_stream(ds, sub)
    eeg = [c for c in rr_labels if c in labels]
    _, _, epochs, ycls = vs.load_validation_subject(ds, sub)
    trials = [(int(e), trig[int(e)] - 1, int(y)) for e, y in zip(epochs, ycls) if int(e) in trig]
    trials = [t for t in trials if t[1] - PRE >= 0 and t[1] + POST <= x24.shape[1]]
    if a.trials:
        trials = trials[:a.trials]
    start = max(0, trials[0][1] - int(a.lead * 1000))
    stop = trials[-1][1] + POST + 200
    x = x24[:, start:stop]
    tset = [t - start for _, t, _ in trials]

    # Python reference: chain output, hash, golden result per trial
    ref = ac.run_chain(x, labels, eeg)
    ref_hash = ac.stream_hash(ref)
    model = hc.load_model()
    _, tables = hg.coef_rom()
    win = np.stack([ref[:, t - PRE:t + POST] for t in tset], axis=2)
    exp = hg.golden(win, PRE, model, tables)
    exp_rej = (np.abs(win[:, PRE - 500:PRE + 1000, :]) > (100 << 10)).any(axis=(0, 1))

    if a.selftest:
        ser = FakeBoard()
    else:
        import serial
        ser = serial.Serial(a.port, 921600, timeout=2.0)
    link = Link(ser)

    def try_ping():
        try:
            return link.ping()
        except TimeoutError:
            return False
    if not try_ping():
        # the PS app keeps the last switched rate (e.g. 4 Mbaud from a previous run)
        if a.selftest or a.baud == 921600:
            sys.exit("no PAIN reply (PS app running? right port?)")
        ser.baudrate = a.baud
        if not try_ping():
            sys.exit("no PAIN reply at 921600 or %d baud (PS app running? right port?)" % a.baud)
    elif a.baud != 921600:
        if link.cmd(b"B" + struct.pack("<I", a.baud), 2) != b"OK":
            sys.exit("baud switch refused")
        time.sleep(0.05)
        ser.baudrate = a.baud
        if not link.ping():
            sys.exit(f"no PAIN reply after switching to {a.baud} baud")
    link.cmd(b"W" + bytes([0]) + struct.pack("<I", 1))                    # PL soft reset
    avg = [labels.index(c) for c in eeg]
    pick = [labels.index(c) for c in ac.PICK]
    link.cmd(b"C" + bytes([len(labels), len(avg)]) + bytes(avg) + bytes(pick))
    # overrun/junk counters are cumulative since boot (a ping at the wrong rate counts as junk): use deltas
    h0 = struct.unpack("<IIII", link.cmd(b"H", 16))

    fb = frames_bytes(x, tset)
    T = fb.shape[0]
    print(f"{ds}/{sub}: {len(labels)} ch, {len(avg)} averaged, {T} frames ({T / 1000:.1f} s), "
          f"{len(tset)} triggers, {fb.shape[1]} B/frame, {'paced 1 kHz' if a.paced else 'link speed'} "
          f"@ {a.baud} baud" + ("  [SELFTEST]" if a.selftest else ""), flush=True)
    got = []
    seen_after = []    # paced: frames (= ms) sent after the epoch's last sample when the result was first polled

    def report(r, sent):
        k = len(got) - 1
        after = sent - (r["trig_frame"] + POST)
        seen_after.append(after)
        when = f"  result seen <= {after} ms after window end" if a.paced else ""
        print(f"  trial {k + 1}/{len(tset)}: board {NAMES[r['cls']]:<8} true {NAMES[trials[k][2]]:<8}"
              f" reject {r['reject']}{when}", flush=True)

    t0 = time.perf_counter()
    chunk = 10 if a.paced else 200
    for i in range(0, T, chunk):
        if a.paced:
            lag = t0 + i / 1000.0 - time.perf_counter()
            if lag > 0:
                time.sleep(lag)
        ser.write(fb[i:i + chunk].tobytes())
        sent = min(i + chunk, T)
        if (i // chunk) % (2 if a.paced else 5) == 0:
            for r in link.poll_results():
                got.append(r)
                report(r, sent)
    t_stream = time.perf_counter() - t0
    for _ in range(50):
        new = link.poll_results()
        for r in new:
            got.append(r)
            report(r, T)
        if len(got) >= len(tset):
            break
        time.sleep(0.05)
    h = list(struct.unpack("<IIII", link.cmd(b"H", 16)))
    h[2] -= h0[2]
    h[3] -= h0[3]

    errs = []
    if len(got) != len(tset):
        errs.append(f"{len(got)} results for {len(tset)} triggers")
    for k, (r, e) in enumerate(zip(got, exp)):
        if r["trig_frame"] != tset[k]:
            errs.append(f"trial {k}: trigger frame {r['trig_frame']} != {tset[k]}")
        if r["cls"] != e["cls"] or r["logits"] != list(e["logits"]) or r["codes"] != list(e["q"]):
            errs.append(f"trial {k}: board != golden (class {r['cls']} vs {e['cls']})")
        if bool(r["reject"]) != bool(exp_rej[k]):
            errs.append(f"trial {k}: reject {r['reject']} != {int(exp_rej[k])}")
    if h[0] != ref_hash or h[1] != T:
        errs.append(f"ARM sample hash {h[0]:08x}/{h[1]} frames != Python {ref_hash:08x}/{T}")
    if h[2] or h[3]:
        errs.append(f"UART overruns {h[2]}, junk bytes {h[3]}")
    y = np.array([t[2] for t in trials[:len(got)]])
    c = np.array([r["cls"] for r in got])
    summary = {
        "subject": a.subject, "mode": "selftest" if a.selftest else f"board {a.port}",
        "paced": a.paced, "baud": a.baud, "frames": T, "channels": len(labels), "averaged": len(avg),
        "triggers": len(tset), "results": len(got), "exact_vs_golden": len(got) - sum("golden" in e for e in errs),
        "arm_hash_match": h[0] == ref_hash and h[1] == T, "uart_overruns": h[2], "junk_bytes": h[3],
        "stream_s": round(t_stream, 2), "frames_per_s": round(T / t_stream, 1),
        "correct_vs_rating": int((y == c).sum()),
        "result_seen_after_window_ms_max": (max(seen_after) if a.paced and seen_after else None),
        "errors": errs[:20],
    }
    print(json.dumps({k: v for k, v in summary.items() if k != "errors"}, indent=2))
    for e in errs[:20]:
        print("  ERROR", e)
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(summary, fh, indent=2)
    print("PASS" if not errs else "FAIL", "(SELFTEST: fake board)" if a.selftest else "")
    sys.exit(0 if not errs else 1)


if __name__ == "__main__":
    main()
