#!/usr/bin/env python3
"""Hardware-in-the-loop host: replays committed epochs through the board and checks them
bit for bit against the golden model.

    PC (this script) --USB-UART--> PS app (ps_app/main.c) --AXI-Lite--> pain_axi --> core (PL)

    python3 scripts/hardware/hil_host.py --port /dev/ttyUSB1            # all 10 epochs
    python3 scripts/hardware/hil_host.py --port /dev/ttyUSB1 --epochs 0 3
    python3 scripts/hardware/hil_host.py --selftest                     # no board: fake PS+PL

Vectors come from sim/ (ep_raw.mem, exp_q.mem, exp_logit.mem, exp_cls.mem), committed.
Replay runs faster than real time: the core counts s_valid pulses, not wall time.
"""
import argparse
import struct
import sys
import time
from pathlib import Path

# word offsets in pain_axi (byte offset / 4)
R_CTRL, R_ID, R_STATUS, R_CLASS = 0x00, 0x01, 0x08, 0x09
R_LOGIT, R_CODES, R_CYCLES, R_LATENCY, R_NPUSH = 0x0A, 0x10, 0x14, 0x15, 0x16
ID_VALUE = 0x50414E01
N_SAMPLES, TRIG_AT = 3000, 1000
F_CLK_HZ = 50e6


def sx(v, bits):
    return v - (1 << bits) if v & (1 << (bits - 1)) else v


def load_vectors(d: Path):
    def lines(name):
        return [l.strip() for l in (d / name).read_text().split() if l.strip()]
    raw = [int(x, 16) for x in lines("ep_raw.mem")]
    q = [int(x, 16) for x in lines("exp_q.mem")]
    lg = [sx(int(x, 16), 40) for x in lines("exp_logit.mem")]
    cl = [int(x, 16) & 3 for x in lines("exp_cls.mem")]
    n = len(cl)
    return dict(raw=raw, q=q, logit=lg, cls=cl, n=n)


class Board:
    """UART protocol of ps_app/main.c."""
    def __init__(self, ser):
        self.s = ser

    def ping(self):
        self.s.reset_input_buffer()
        self.s.write(b"P")
        return self.s.read(4) == b"PAIN"

    def wr(self, reg, val):
        self.s.write(b"W" + bytes([reg]) + struct.pack("<I", val & 0xFFFFFFFF))

    def rd(self, reg):
        self.s.write(b"R" + bytes([reg]))
        b = self.s.read(4)
        if len(b) != 4:
            raise TimeoutError(f"no reply reading reg {reg:#x}")
        return struct.unpack("<I", b)[0]

    def push_epoch(self, words):
        buf = bytearray()
        for n, w in enumerate(words):
            buf.append(ord("S"))
            cz, c3, c4 = w & 0xFFFFF, (w >> 20) & 0xFFFFF, (w >> 40) & 0xFFFFF
            for v in (cz, c3, c4):
                v = sx(v, 20) & 0xFFFFFF           # sign-extend to 24 bit
                buf += v.to_bytes(3, "little")
            buf.append(1 if n == TRIG_AT else 0)
        self.s.write(bytes(buf))
        self.s.flush()


def wait_done(b: Board, timeout=30.0):
    """Poll STATUS until DONE; returns the last status word."""
    t1 = time.time()
    while True:
        st = b.rd(R_STATUS)
        if st & 2:
            return st
        if time.time() - t1 > timeout:
            raise TimeoutError("DONE flag never set")
        time.sleep(0.005)


def read_result(b: Board):
    """Class, 3 logits, 16 codes, latency and sample count from pain_axi."""
    cls = b.rd(R_CLASS) & 3
    logits = []
    for k in range(3):
        lo, hi = b.rd(R_LOGIT + 2 * k), b.rd(R_LOGIT + 2 * k + 1)
        logits.append(sx(((hi & 0xFF) << 32) | lo, 40))
    codes = []
    for k in range(4):
        codes += list(b.rd(R_CODES + k).to_bytes(4, "little"))
    return dict(cls=cls, logits=logits, codes=codes, lat=b.rd(R_LATENCY), npush=b.rd(R_NPUSH))


def run_words(b: Board, words, timeout=30.0):
    """Soft reset, push one 3000-sample epoch (trigger at 1000), wait, read back."""
    b.wr(R_CTRL, 1)                                 # soft reset: clears buffer + counters
    time.sleep(0.01)
    t0 = time.time()
    b.push_epoch(words)
    t_push = time.time() - t0
    st = wait_done(b, timeout)
    r = read_result(b)
    r.update(dropped=st >> 16, t_push=t_push)
    return r


def compare(r, cls, logits, codes):
    errs = []
    if r["cls"] != cls:
        errs.append(f"class {r['cls']} != {cls}")
    if r["logits"] != list(logits):
        errs.append(f"logits {r['logits']} != {list(logits)}")
    if r["codes"] != list(codes):
        errs.append(f"codes {r['codes']} != {list(codes)}")
    if r["npush"] != N_SAMPLES:
        errs.append(f"npush {r['npush']} != {N_SAMPLES}")
    return errs


def run_epoch(b: Board, vec, e, timeout=30.0):
    words = vec["raw"][e * N_SAMPLES:(e + 1) * N_SAMPLES]
    r = run_words(b, words, timeout)
    errs = compare(r, vec["cls"][e], vec["logit"][e * 3:e * 3 + 3], vec["q"][e * 16:e * 16 + 16])
    r.update(ok=not errs, errs=errs)
    return r


# ---------------------------------------------------------------- selftest fake board
class FakeSerial:
    """Implements the PS app protocol and a pain_axi stand-in that returns the golden result for
    whichever epoch's samples were pushed (identified from the first sample). Tests host logic only.

    responder: optional callable(samples) -> (cls, logits[3], codes[16]) for vector sets other than
    sim/*.mem (used by hil_fullset.py and hil_live.py); vec is then unused."""
    def __init__(self, vec=None, responder=None):
        self.vec, self.rx, self.tx = vec, bytearray(), bytearray()
        self.samples, self.done, self.lat = [], False, 0
        self.responder, self._resp = responder, None

    def reset_input_buffer(self):
        self.tx.clear()

    def flush(self):
        pass

    def write(self, data):
        self.rx += data
        self._parse()

    def read(self, n):
        out, self.tx = bytes(self.tx[:n]), self.tx[n:]
        return out

    def _epoch(self):
        first = self.samples[0]
        for e in range(self.vec["n"]):
            if self.vec["raw"][e * N_SAMPLES] == first:
                return e
        raise RuntimeError("fake: epoch not recognised")

    def _regs(self, r):
        if self.responder is not None:
            return self._regs_responder(r)
        e = self._epoch() if self.samples else 0
        v = self.vec
        if r == R_ID: return ID_VALUE
        if r == R_STATUS: return (2 if self.done else 0) | (0 << 16)
        if r == R_CLASS: return v["cls"][e]
        if R_LOGIT <= r < R_LOGIT + 6:
            k, hi = divmod(r - R_LOGIT, 2)
            x = v["logit"][e * 3 + k] & ((1 << 40) - 1)
            return (x >> 32) if hi else (x & 0xFFFFFFFF)
        if R_CODES <= r < R_CODES + 4:
            return int.from_bytes(bytes(v["q"][e * 16 + 4 * (r - R_CODES):e * 16 + 4 * (r - R_CODES) + 4]), "little")
        if r == R_LATENCY: return 2305000
        if r == R_NPUSH: return len(self.samples)
        return 0

    def _regs_responder(self, r):
        if r == R_ID: return ID_VALUE
        if r == R_STATUS: return 2 if self.done else 0
        if r == R_LATENCY: return 2305000
        if r == R_NPUSH: return len(self.samples)
        if r in (R_CLASS,) or R_LOGIT <= r < R_LOGIT + 6 or R_CODES <= r < R_CODES + 4:
            if self._resp is None:
                self._resp = self.responder(self.samples)
            cls, logits, codes = self._resp
            if r == R_CLASS: return cls
            if R_LOGIT <= r < R_LOGIT + 6:
                k, hi = divmod(r - R_LOGIT, 2)
                x = logits[k] & ((1 << 40) - 1)
                return (x >> 32) if hi else (x & 0xFFFFFFFF)
            k = r - R_CODES
            return int.from_bytes(bytes(codes[4 * k:4 * k + 4]), "little")
        return 0

    def _parse(self):
        b = self.rx
        while b:
            c = b[0]
            if c == ord("P"):
                self.tx += b"PAIN"; del b[:1]
            elif c == ord("W"):
                if len(b) < 6: return
                reg = b[1]
                if reg == R_CTRL and b[2] & 1:
                    self.samples, self.done, self._resp = [], False, None
                del b[:6]
            elif c == ord("R"):
                if len(b) < 2: return
                self.tx += struct.pack("<I", self._regs(b[1])); del b[:2]
            elif c == ord("S"):
                if len(b) < 11: return                  # 'S' + cz c3 c4 (3 B each) + trigger byte
                v = [sx(int.from_bytes(b[1 + 3 * i:4 + 3 * i], "little"), 24) & 0xFFFFF for i in range(3)]
                self.samples.append(v[0] | (v[1] << 20) | (v[2] << 40))
                if len(self.samples) == N_SAMPLES: self.done = True
                del b[:11]
            else:
                del b[:1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="/dev/ttyUSB1")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--epochs", type=int, nargs="*")
    ap.add_argument("--vectors", default=str(Path(__file__).resolve().parents[2] / "sim"))
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()

    vec = load_vectors(Path(a.vectors))
    if a.selftest:
        ser = FakeSerial(vec)
    else:
        import serial
        ser = serial.Serial(a.port, a.baud, timeout=2.0)
    b = Board(ser)
    if not b.ping():
        sys.exit("no PAIN reply from the PS app (is it running? right port/baud?)")
    if b.rd(R_ID) != ID_VALUE:
        sys.exit("pain_axi ID register mismatch (bitstream not loaded?)")

    epochs = a.epochs if a.epochs else list(range(vec["n"]))
    npass = 0
    print(f"{'epoch':>5} {'class':>5} {'latency cyc':>12} {'ms@50MHz':>9} {'push s':>7}  result")
    for e in epochs:
        r = run_epoch(b, vec, e)
        npass += r["ok"]
        print(f"{e:>5} {r['cls']:>5} {r['lat']:>12} {r['lat']/F_CLK_HZ*1e3:>9.2f} {r['t_push']:>7.2f}  "
              + ("PASS" if r["ok"] else "FAIL " + "; ".join(r["errs"])))
    print(f"{'PASS' if npass == len(epochs) else 'FAIL'}: {npass}/{len(epochs)} epochs bit-exact on the board"
          + (" (SELFTEST: fake board, tests host logic only)" if a.selftest else ""))
    sys.exit(0 if npass == len(epochs) else 1)


if __name__ == "__main__":
    main()
