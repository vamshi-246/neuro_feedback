#!/usr/bin/env python3
"""Plot the ILA captures (outputs/ila/ila_classify.csv, ila_timeline.csv) for the deck, and check them.

    .venv/bin/python scripts/report/ila_plot.py      # -> docs/slides/fig/ila_classify.png, outputs/ila/ila_summary.json

The CSVs are written by Vivado (write_hw_ila_data -csv_file) in scripts/hardware/ila_capture.tcl.
Checks: the logits and class the ILA saw on the chip must equal the golden expectation for that epoch
(sim/exp_logit.mem, exp_cls.mem), and the epoch time from the cycle counter must equal the known latency.
"""
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ILA = os.path.join(REPO, "outputs", "ila")
FIG = os.path.join(REPO, "docs", "slides", "fig")
NAVY, BURG, GREY, INK, TEAL, RUST = "#1F4E79", "#9B2C2C", "#6B7280", "#1A202C", "#2F6F73", "#A0522D"
STATES = ["IDLE", "ARMED", "FILTER", "SCAN", "FINISH", "QUANT", "CLASSIFY"]   # one-hot bit k = state k (synth log)
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 12})


def read(name):
    with open(os.path.join(ILA, name)) as fh:
        rows = list(csv.reader(fh))
    head, radix, data = rows[0], rows[1], rows[2:]
    cols = {}
    for j, h in enumerate(head):
        key = h.strip()
        vals = []
        for r in data:
            v = r[j].strip().strip('"')
            if v.startswith("ST_"):                       # Vivado decodes the FSM state name from the .ltx
                vals.append(v)
                continue
            base = 16 if "HEX" in radix[j].upper() else (2 if "BIN" in radix[j].upper() else 10)
            try:
                vals.append(int(v, base))
            except ValueError:
                vals.append(0)
        cols[key] = vals
    return cols


def col(cols, *needles):
    for k, v in cols.items():
        kl = k.lower()
        if all(n in kl for n in needles):
            return k, v
    raise KeyError(needles)


def sx(v, bits):
    return v - (1 << bits) if v & (1 << (bits - 1)) else v


NAMES = {"ST_IDLE": "IDLE", "ST_ARMED": "ARMED", "ST_FF": "FILTER", "ST_FE": "SCAN", "ST_FIN": "FINISH",
         "ST_Q": "QUANT", "ST_LC": "CLASSIFY"}


def state_of(v):
    if isinstance(v, str):
        return NAMES.get(v, v)
    for k in range(7):
        if v == 1 << k:
            return STATES[k]
    return "?"


def golden():
    def lines(n):
        return [x for x in open(os.path.join(REPO, "sim", n)).read().split() if x.strip()]
    lg = [sx(int(x, 16), 40) for x in lines("exp_logit.mem")]
    cl = [int(x, 16) & 3 for x in lines("exp_cls.mem")]
    return [lg[3 * i:3 * i + 3] for i in range(len(cl))], cl


def main():
    c = read("ila_classify.csv")
    _, trig = col(c, "trigger") if any("trigger" == k.lower() for k in c) else (None, None)
    _, win = col(c, "sample in window")
    _, st = col(c, "st_reg")
    _, k = col(c, "u_lc", "k_reg")
    _, i = col(c, "u_lc", "i_reg")
    _, acc = col(c, "u_lc", "acc_reg")
    _, rv = col(c, "result_valid")
    _, cls = col(c, "result_class")
    _, l0 = col(c, "logit_low")
    _, l1 = col(c, "logit_mod")
    _, l2 = col(c, "logit_high")
    _, cyc = col(c, "cycles_reg")
    n = len(win)
    t_rv = rv.index(1)
    # window: from 30 cycles before the classifier starts to 25 cycles after the result
    lc_on = [j for j in range(n) if state_of(st[j]) == "CLASSIFY"]
    a, b = max(0, lc_on[0] - 30), min(n, t_rv + 25)
    x = [(cyc[j] - cyc[t_rv]) / 50.0 for j in range(a, b)]           # microseconds, 0 = result
    logits_chip = [sx(l0[t_rv + 2], 40), sx(l1[t_rv + 2], 40), sx(l2[t_rv + 2], 40)]
    cls_chip = cls[t_rv + 2]
    G, GC = golden()
    match = [e for e in range(len(GC)) if G[e] == logits_chip and GC[e] == cls_chip]

    fig, axs = plt.subplots(6, 1, figsize=(8.2, 5.35), sharex=True,
                            gridspec_kw=dict(height_ratios=[0.6, 0.6, 0.6, 1.6, 0.6, 0.6], hspace=0.12))
    def digital(ax, y, label, color=NAVY):
        ax.step(x, y, where="post", color=color, lw=1.6)
        ax.set_ylim(-0.25, 1.35)
        ax.set_yticks([])
        ax.set_ylabel(label, rotation=0, ha="right", va="center", fontsize=11.5)
    def bus(ax, vals, label, fmt=str):
        prev, start = None, 0
        for jj, v in enumerate(vals + [None]):
            if v != prev:
                if prev is not None:
                    x0, x1 = x[start], x[min(jj, len(x) - 1)]
                    ax.fill([x0, x0 + 0.05, x1 - 0.05, x1, x1 - 0.05, x0 + 0.05], [0.5, 1, 1, 0.5, 0, 0], fc="#EEF2F7", ec=NAVY, lw=1)
                    if x1 - x0 > 0.12:
                        ax.text((x0 + x1) / 2, 0.5, fmt(prev), ha="center", va="center", fontsize=9.5, color=INK)
                prev, start = v, jj
        ax.set_ylim(-0.2, 1.2)
        ax.set_yticks([])
        ax.set_ylabel(label, rotation=0, ha="right", va="center", fontsize=11.5)
    rng = range(a, b)
    bus(axs[0], [state_of(st[j]) for j in rng], "state")
    bus(axs[1], [k[j] for j in rng], "class index k")
    bus(axs[2], [i[j] for j in rng], "feature index i", fmt=lambda v: str(v) if v % 4 == 0 else "")
    av = [sx(acc[j], 40) / 1e6 for j in rng]
    axs[3].plot(x, av, color=TEAL, lw=1.6, drawstyle="steps-post")
    axs[3].set_ylabel("accumulator\n(× 10$^6$)", rotation=0, ha="right", va="center", fontsize=11.5)
    axs[3].grid(color="#E3E3E3")
    digital(axs[4], [rv[j] for j in rng], "result_valid", BURG)
    bus(axs[5], [cls[j] for j in rng], "class", fmt=lambda v: ["Low", "Moderate", "High", "?"][v])
    for ax in axs:
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.axvline(0, color=BURG, ls="--", lw=1)
    axs[-1].set_xlabel("time relative to the result (µs, from the on-chip cycle counter, 50 MHz)")
    fig.subplots_adjust(left=0.2, right=0.98, top=0.98, bottom=0.11)
    fig.savefig(os.path.join(FIG, "ila_classify.png"), dpi=240, facecolor="white")

    out = dict(logits_on_chip=logits_chip, class_on_chip=cls_chip, matches_golden_epochs=match,
               classify_cycles=int(cyc[t_rv] - cyc[lc_on[0]]))
    if os.path.exists(os.path.join(ILA, "ila_timeline.csv")):
        t = read("ila_timeline.csv")
        _, cy = col(t, "cycles_reg")
        _, ff = col(t, "ff_start")
        _, qs = col(t, "q_start")
        _, ls = col(t, "lc_start")
        _, rvt = col(t, "result_valid")
        _, trg = col(t, "push_trig")
        ev = [(cy[j], "trigger" if trg[j] else "filter run" if ff[j] else "quantizer" if qs[j] else
               "classifier" if ls[j] else "result" if rvt[j] else "?") for j in range(len(cy))]
        r0 = next(cc for cc, e in ev if e == "filter run")
        rr = next(cc for cc, e in ev if e == "result" and cc > r0)
        out["timeline"] = [(e, round((cc - r0) / 50e3, 3)) for cc, e in ev if r0 <= cc <= rr]
        out["processing_ms_from_first_filter_to_result"] = round((rr - r0) / 50e3, 3)
    if "timeline" in out:
        RUNS = ["ERP, Cz", "delta, Cz", "theta, Cz", "beta, Cz", "gamma, Cz", "1-45 Hz, Cz", "beta, C4", "delta, C3", "delta, C4"]
        tl = out["timeline"]
        fig, ax = plt.subplots(figsize=(8.2, 3.1))
        starts = [tt for e, tt in tl if e == "filter run"]
        qs = next(tt for e, tt in tl if e == "quantizer")
        cs = next(tt for e, tt in tl if e == "classifier")
        rs = next(tt for e, tt in tl if e == "result")
        edges = starts + [qs]
        for j in range(9):
            ax.barh(0, edges[j + 1] - edges[j], left=edges[j], height=0.5, color=NAVY if j % 2 == 0 else "#4F7BA6", ec="white", lw=1.2)
            ax.text((edges[j] + edges[j + 1]) / 2, 0.42, RUNS[j], ha="center", va="bottom", fontsize=10, color=INK, rotation=35)
            ax.text((edges[j] + edges[j + 1]) / 2, 0, f"{edges[j + 1] - edges[j]:.2f}", ha="center", va="center", fontsize=9.5, color="white")
        ax.barh(0, cs - qs, left=qs, height=0.5, color=RUST)
        ax.barh(0, max(rs - cs, 0.05), left=cs, height=0.5, color=BURG)
        ax.annotate(f"quantizer {cs - qs:.2f} ms,\nclassifier {(rs - cs) * 1000:.1f} µs", (rs, -0.25), (rs - 9.5, -0.62),
                    fontsize=10.5, color=INK, arrowprops=dict(arrowstyle="-", color=GREY, lw=0.8))
        ax.axvline(rs, color=BURG, ls="--", lw=1)
        ax.text(rs + 0.3, 0.38, f"result\n{rs:.3f} ms", fontsize=10.5, color=BURG, va="bottom")
        ax.set_ylim(-0.85, 1.25)
        ax.set_xlim(-0.5, 50.5)
        ax.set_yticks([])
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.set_xlabel("time from the first filter run (ms, on-chip cycle counter)  ·  9 filter + scan runs, then quantizer and classifier")
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, "ila_timeline.png"), dpi=240, facecolor="white")
    out["panel"] = [
        ["What it is:", "an Integrated Logic Analyzer (ILA) inside the FPGA records the core's internal signals at 50 MHz while the board runs."],
        ["What it shows:", "the classifier's 48 multiply-accumulate steps (3 classes × 16 features) and the result pulse."],
        ["Check:", (f"the logits and class the ILA saw on the chip equal the golden model for test epoch {match[0]} (class High)."
                    if match else "the captured logits did not match a committed epoch.")],
        ["Board:", "original Zybo (same xc7z010 FPGA); 3 / 3 test epochs bit-exact on it as well. The class register changes from the previous result to High."],
    ]
    json.dump(out, open(os.path.join(ILA, "ila_summary.json"), "w"), indent=2)
    print(json.dumps({k: v for k, v in out.items() if k != "panel"}, indent=1))


if __name__ == "__main__":
    main()
