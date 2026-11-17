#!/usr/bin/env python3
"""Slice committed epochs into the Route F demo ROMs (RTL/mem/demo_samples.mem, demo_expect.mem).
Default epochs: 0 = High, 1 = Moderate, 3 = Low (sim/exp_cls.mem), selected by sw[1:0] = 0, 1, 2.
Expect word (256 bit, hex): [255:250] 0, [249:248] class, [247:128] logits {high,mod,low} 40 bit each,
[127:0] 16 feature codes (byte i = code i), matching feature_codes[8*i +: 8] of the core."""
import sys
from pathlib import Path
root = Path(__file__).resolve().parents[2]
sim, out = root / "sim", root / "RTL" / "mem"
epochs = [int(x) for x in sys.argv[1:]] or [0, 1, 3]
raw = (sim / "ep_raw.mem").read_text().split()
q = [int(x, 16) for x in (sim / "exp_q.mem").read_text().split()]
lg = [int(x, 16) for x in (sim / "exp_logit.mem").read_text().split()]
cl = [int(x, 16) & 3 for x in (sim / "exp_cls.mem").read_text().split()]
with open(out / "demo_samples.mem", "w") as f:
    for e in epochs:
        f.write("\n".join(raw[e * 3000:(e + 1) * 3000]) + "\n")
with open(out / "demo_expect.mem", "w") as f:
    for e in epochs:
        codes = sum(q[e * 16 + i] << (8 * i) for i in range(16))
        logits = lg[e * 3] | (lg[e * 3 + 1] << 40) | (lg[e * 3 + 2] << 80)
        word = (cl[e] << 248) | (logits << 128) | codes
        f.write(f"{word:064x}\n")
print("epochs", epochs, "classes", [cl[e] for e in epochs])
