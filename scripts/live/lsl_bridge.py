#!/usr/bin/env python3
"""Live bridge: any LSL EEG stream (e.g. the lab's ANT Neuro eego via its LSL output or OpenViBE's LSL output)
-> raw frames over UART -> Zybo (ARM preprocessing, ps_app/arm_chain.c) -> PL classifier.

The laptop only forwards raw samples, as in arm_stream.py: every EEG channel (up to 64), 1 kHz, int24 at 2^-5 uV,
unfiltered and unreferenced; the ARM does the average reference, DC removal, notch and the PL feeding.

    amplifier --USB--> lab PC (eego / OpenViBE, LSL out) --LAN--> this laptop --UART 4 Mbaud--> Zybo

Triggers (stimulus onsets) come from an LSL marker stream (e.g. the amplifier's TTL trigger input forwarded as
markers) or from the keyboard (press Enter; demo mode). Each trigger yields one result 2 s later.

Everything sent is recorded (--record file.npz), and at the end the run is verified exactly: the ARM's hash over
all samples it fed the PL must equal the Python reference chain on the recorded frames, and every board result
must equal the golden model on that chain output. So a live demo is also a bit-exactness test on real signal.

    # without the lab: a simulated amplifier replays a raw recording as a live LSL stream
    .venv/bin/python scripts/live/lsl_bridge.py --fake-amp ds005284/sub-015 --selftest --seconds 60
    .venv/bin/python scripts/live/lsl_bridge.py --fake-amp ds005284/sub-015 --port /dev/ttyUSB1 --seconds 120
    # in the lab
    .venv/bin/python scripts/live/lsl_bridge.py --stream-type EEG --port /dev/ttyUSB1 --keyboard --record run1.npz
"""
import argparse
import os
import queue
import re
import struct
import sys
import threading
import time

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [os.path.join(REPO, "scripts", d) for d in ("live", "hardware", "preprocessing")]
import arm_chain as ac      # noqa: E402
import arm_stream as ast    # noqa: E402

FS_OUT = 1000
MAX_CH = 64
HOLD = 300           # frames held back before sending, so a late-arriving marker can still be placed
NON_EEG = re.compile(r"^(trig|trigger|counter|bip|aux|eog|heog|veog|ecg|ekg|emg|gsr|resp|status|sample|"
                     r"x|y|z|acc|ref|gnd)", re.I)


# ------------------------------------------------------------------ simulated amplifier (no lab needed)

def fake_amp(dsub, speed, generic_labels, stop):
    """LSL outlets replaying a raw continuous recording at its native rate, float32 uV, plus string markers at
    the located rated trials (what an amplifier with a TTL trigger input would provide)."""
    import pylsl
    ds, sub = dsub.split("/")
    sp, fp = ac.cont_paths(ds, sub)
    g = ac._eeglab(sp)
    nb, pn, fs = int(g("nbchan")), int(g("pnts")), float(g("srate"))
    x = np.memmap(fp, "<f4", "r", shape=(nb, pn), order="F")
    import ica_cleaning as ic
    labels = [ic.canonical(c.labels) for c in np.atleast_1d(g("chanlocs"))]
    _, _, trig, _ = ac.load_stream(ds, sub)                     # 1-based onsets on the 1 kHz grid
    mark = sorted(int(round((t - 1) * fs / 1000.0)) for t in trig.values())
    info = pylsl.StreamInfo("FakeAmp-" + sub, "EEG", nb, fs, pylsl.cf_float32, "fakeamp-" + sub)
    chs = info.desc().append_child("channels")
    for i, lab in enumerate(labels):
        c = chs.append_child("channel")
        c.append_child_value("label", f"Ch{i}" if generic_labels else lab)
        c.append_child_value("unit", "microvolts")
        c.append_child_value("type", "EEG")
    out = pylsl.StreamOutlet(info, chunk_size=20)
    mout = pylsl.StreamOutlet(pylsl.StreamInfo("FakeAmp-markers", "Markers", 1, 0, pylsl.cf_string, "fakeamp-m"))
    start = max(0, (mark[0] if mark else 0) - int(10 * fs))
    i, mi, t0 = start, 0, time.perf_counter()
    while mi < len(mark) and mark[mi] < start:
        mi += 1
    chunk = int(fs * 0.02)
    while not stop.is_set() and i < pn:
        due = t0 + (i - start) / fs / speed
        lag = due - time.perf_counter()
        if lag > 0:
            time.sleep(lag)
        block = np.ascontiguousarray(x[:, i:i + chunk].T)
        stamp = pylsl.local_clock()
        out.push_chunk(block.tolist(), stamp)
        while mi < len(mark) and mark[mi] < i + block.shape[0]:
            # marker timestamp = the stamp the outlet gives that sample (last sample at `stamp`)
            mout.push_sample(["stim"], stamp - (i + block.shape[0] - 1 - mark[mi]) / fs)
            mi += 1
        i += block.shape[0]


# ------------------------------------------------------------------ bridge

class Resampler:
    """Stateful linear interpolation from fs_in to 1 kHz on the sample grid (exact pass-through at 1000 Hz)."""

    def __init__(self, fs_in, n_ch):
        self.r = fs_in / FS_OUT
        self.prev = None
        self.n_in = 0           # input samples consumed
        self.n_out = 0          # output samples produced

    def push(self, x):          # x: [n, ch] float
        if abs(self.r - 1.0) < 1e-9:
            self.n_in += x.shape[0]
            self.n_out += x.shape[0]
            return x
        buf = x if self.prev is None else np.vstack([self.prev[None], x])
        off = self.n_in - (0 if self.prev is None else 1)
        out = []
        while True:
            pos = self.n_out * self.r - off
            if pos + 1 >= buf.shape[0]:
                break
            k = int(np.floor(pos))
            f = pos - k
            out.append((1 - f) * buf[k] + f * buf[k + 1])
            self.n_out += 1
        self.n_in += x.shape[0]
        self.prev = x[-1]
        return np.array(out) if out else np.zeros((0, x.shape[1]))

    def out_index(self, in_index):
        return int(round(in_index / self.r))


def resolve(kind, name, timeout):
    import pylsl
    res = [s for s in pylsl.resolve_byprop("type", kind, timeout=timeout) if not name or name in s.name()]
    if not res:
        sys.exit(f"no LSL stream of type {kind!r}{' named *' + name + '*' if name else ''} found")
    return res[0]


def channel_labels(info, override):
    if override:
        labs = [l.strip() for l in open(override) if l.strip()]
    else:
        labs, ch = [], info.desc().child("channels").child("channel")
        while not ch.empty():
            labs.append(ch.child_value("label"))
            ch = ch.next_sibling()
    if len(labs) != info.channel_count():
        sys.exit(f"{len(labs)} labels for {info.channel_count()} channels (use --labels FILE, one per line)")
    return labs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stream-type", default="EEG")
    ap.add_argument("--stream-name", default="")
    ap.add_argument("--markers", default="Markers", help="LSL marker stream type ('' to disable)")
    ap.add_argument("--labels", default="", help="file with one channel label per line (if the stream has Ch0..)")
    ap.add_argument("--keyboard", action="store_true", help="Enter = trigger now (demo)")
    ap.add_argument("--port", default="/dev/ttyUSB1")
    ap.add_argument("--baud", type=int, default=4000000)
    ap.add_argument("--selftest", action="store_true", help="FakeBoard instead of the Zybo")
    ap.add_argument("--fake-amp", default="", help="ds/sub: simulate the amplifier from a raw recording")
    ap.add_argument("--fake-generic-labels", action="store_true", help="fake amp sends Ch0.. labels")
    ap.add_argument("--speed", type=float, default=1.0, help="fake amp replay speed (1 = real time)")
    ap.add_argument("--seconds", type=float, default=0, help="stop after this many seconds of signal")
    ap.add_argument("--record", default="", help="save sent frames + triggers + results (.npz)")
    a = ap.parse_args()
    import pylsl
    import hw_common as hc
    import hw_golden as hg

    stop = threading.Event()
    if a.fake_amp:
        threading.Thread(target=fake_amp, args=(a.fake_amp, a.speed, a.fake_generic_labels, stop),
                         daemon=True).start()
        time.sleep(2.0)
    info0 = resolve(a.stream_type, a.stream_name or ("FakeAmp" if a.fake_amp else ""), 10)
    inlet = pylsl.StreamInlet(info0, max_buflen=10, processing_flags=pylsl.proc_clocksync | pylsl.proc_dejitter)
    info = inlet.info(timeout=10)            # full metadata (channel labels) only comes with the inlet
    labels_all = channel_labels(info, a.labels)
    import ica_cleaning as ic
    canon = [ic.canonical(l) for l in labels_all]
    eeg_idx = [i for i, l in enumerate(canon) if not NON_EEG.match(l)][:MAX_CH]
    labels = [canon[i] for i in eeg_idx]
    missing = [c for c in ac.PICK if c not in labels]
    if missing:
        sys.exit(f"channels {missing} not in the stream labels {labels[:12]}...: pass --labels with the cap layout")
    fs_in = info.nominal_srate()
    print(f"stream {info.name()!r}: {info.channel_count()} ch at {fs_in:g} Hz; sending {len(labels)} EEG channels "
          f"({', '.join(labels[:6])}...), resampled to 1 kHz: {abs(fs_in - FS_OUT) > 1e-9}", flush=True)
    minlet = None
    if a.markers:
        try:
            minfo = resolve(a.markers, "FakeAmp" if a.fake_amp else "", 3)
            minlet = pylsl.StreamInlet(minfo, processing_flags=pylsl.proc_clocksync)
            print(f"markers from {minfo.name()!r}", flush=True)
        except SystemExit:
            print("no marker stream: triggers from the keyboard only" if a.keyboard else "no marker stream", flush=True)

    keyq = queue.Queue()
    if a.keyboard:
        threading.Thread(target=lambda: [keyq.put(1) for _ in iter(sys.stdin.readline, "")], daemon=True).start()

    # board link (same protocol and checks as arm_stream.py)
    if a.selftest:
        ser = ast.FakeBoard()
    else:
        import serial
        ser = serial.Serial(a.port, 921600, timeout=2.0)
    link = ast.Link(ser)
    try:
        ok = link.ping()
    except TimeoutError:
        ok = False
    if not ok and not a.selftest:
        ser.baudrate = a.baud
        ok = link.ping()
    if not ok:
        sys.exit("no PAIN reply from the board")
    if ser.baudrate != a.baud:
        if link.cmd(b"B" + struct.pack("<I", a.baud), 2) != b"OK":
            sys.exit("baud switch refused")
        time.sleep(0.05)
        ser.baudrate = a.baud
        assert link.ping()
    link.cmd(b"W" + bytes([0]) + struct.pack("<I", 1))
    pick = [labels.index(c) for c in ac.PICK]
    link.cmd(b"C" + bytes([len(labels), len(labels)]) + bytes(range(len(labels))) + bytes(pick))
    h0 = struct.unpack("<IIII", link.cmd(b"H", 16))

    rs = Resampler(fs_in, len(labels))
    pending = []          # (output index, frame int24 row)
    sent, trig_out, results, stamps = [], [], [], []
    t_first, n_in = None, 0
    in_stamps = []        # timestamp of every input sample (for marker placement)
    last_poll = time.perf_counter()
    try:
        while True:
            chunk, ts = inlet.pull_chunk(timeout=0.05, max_samples=512)
            if chunk:
                x = np.asarray(chunk, np.float64)[:, eeg_idx]
                if t_first is None:
                    t_first = ts[0]
                in_stamps.extend(ts)
                n_in += x.shape[0]
                y = rs.push(x)
                for row in y:
                    v = np.clip(np.round(row * (1 << ac.IN_LSB_EXP)), -(1 << 23), (1 << 23) - 1).astype(np.int64)
                    pending.append(v)
            # triggers
            if minlet is not None:
                ms, mts = minlet.pull_chunk(timeout=0.0)
                for m, t in zip(ms, mts):
                    if in_stamps:
                        k = int(np.searchsorted(np.asarray(in_stamps), t))
                        trig_out.append(rs.out_index(min(k, len(in_stamps) - 1)))
            while not keyq.empty():
                keyq.get()
                trig_out.append(len(sent) + len(pending))
                print(f"  trigger (keyboard) at sample {trig_out[-1]}", flush=True)
            # send frames older than HOLD
            n_send = max(0, len(pending) - HOLD)
            if n_send:
                tset = set(trig_out)
                rows = np.array(pending[:n_send])
                base = len(sent)
                fb = ast.frames_bytes(rows.T, [k - base for k in tset if base <= k < base + n_send])
                ser.write(fb.tobytes())
                sent.extend(pending[:n_send])
                del pending[:n_send]
            if time.perf_counter() - last_poll > 0.05:
                last_poll = time.perf_counter()
                for r in link.poll_results():
                    lat = (len(sent) - (r["trig_frame"] + ast.POST))
                    results.append(r)
                    stamps.append(lat)
                    print(f"  result {len(results)}: {ast.NAMES[r['cls']]:<8} reject {r['reject']}  trigger sample "
                          f"{r['trig_frame']}  seen <= {lat} ms after its window ended", flush=True)
            if a.seconds and len(sent) >= a.seconds * FS_OUT:
                break
    except KeyboardInterrupt:
        pass
    stop.set()
    # flush the rest (no new samples) and collect remaining results
    if pending:
        base = len(sent)
        rows = np.array(pending)
        fb = ast.frames_bytes(rows.T, [k - base for k in set(trig_out) if base <= k < base + len(pending)])
        ser.write(fb.tobytes())
        sent.extend(pending)
    for _ in range(40):
        for r in link.poll_results():
            results.append(r)
        time.sleep(0.05)
    h = struct.unpack("<IIII", link.cmd(b"H", 16))

    # exact verification on what was actually sent
    X = np.array(sent).T
    ref = ac.run_chain(X, labels, labels)
    ok_hash = h[0] == ac.stream_hash(ref) and h[1] == X.shape[1]
    model = hc.load_model()
    _, tables = hg.coef_rom()
    trig_valid = sorted(t for t in set(trig_out) if t - ast.PRE >= 0 and t + ast.POST <= X.shape[1])
    exact = 0
    for r in results:
        t = r["trig_frame"]
        e = hg.golden(ref[:, t - ast.PRE:t + ast.POST, None], ast.PRE, model, tables)[0]
        exact += int(r["cls"] == e["cls"] and r["logits"] == list(e["logits"]) and r["codes"] == list(e["q"]))
    over, junk = h[2] - h0[2], h[3] - h0[3]
    print(f"\nsent {X.shape[1]} frames ({X.shape[1] / FS_OUT:.1f} s, {X.shape[0]} ch), {len(trig_valid)} triggers, "
          f"{len(results)} results; bit-exact vs golden {exact}/{len(results)}; ARM hash == Python: {ok_hash}; "
          f"overruns {over}, junk {junk}")
    if a.record:
        np.savez_compressed(a.record, frames=X.astype(np.int32), labels=np.array(labels), triggers=np.array(trig_valid),
                            results=np.array([[r["cls"], r["reject"], r["trig_frame"]] for r in results]),
                            fs_in=fs_in)
    good = ok_hash and exact == len(results) and len(results) == len(trig_valid) and not over and not junk
    print("PASS" if good else "FAIL", "(SELFTEST: fake board)" if a.selftest else "")
    sys.exit(0 if good else 1)


if __name__ == "__main__":
    main()
