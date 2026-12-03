#!/usr/bin/env python3
"""Figures for the Blueprint Classic deck (docs/BLUEPRINT_CLASSIC.md): RTL schematic, system diagram, plots.

    .venv/bin/python scripts/report/blueprint_figures.py      # -> docs/slides/fig/*.png (+ .svg)
Plot numbers are read from committed result JSONs.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(REPO, "docs", "slides", "fig")
NAVY, TEAL, RUST, FOREST, OLIVE, OCHRE, PLUM, BURG = ("#1F4E79", "#2F6F73", "#A0522D", "#2F6B4F", "#6B6B2F",
                                                     "#B07D12", "#5B3E7A", "#9B2C2C")
INK, GREY, WIRE, PALE = "#1A202C", "#6B7280", "#111111", "#A9BCD0"
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 12,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#8A8F98",
                     "axes.grid": True, "grid.color": "#E3E3E3", "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "xtick.color": "#3A3F47", "ytick.color": "#3A3F47", "axes.labelcolor": INK})


def J(p):
    return json.load(open(os.path.join(REPO, p)))


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=240, facecolor="white")
    fig.savefig(os.path.join(OUT, name + ".svg"), facecolor="white")
    plt.close(fig)


def tint(c, a=0.13):
    c = matplotlib.colors.to_rgb(c)
    return tuple(1 - a * (1 - v) for v in c)


# ------------------------------------------------------------------ drawing helpers (inches)
class Canvas:
    def __init__(self, w, h):
        self.fig = plt.figure(figsize=(w, h))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, w)
        self.ax.set_ylim(0, h)
        self.ax.axis("off")

    def block(self, x, y, w, h, title, lines, color, title_size=12.5, size=10.5):
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06",
                                         fc=tint(color), ec=color, lw=1.8))
        self.ax.text(x + w / 2, y + h - 0.13, title, ha="center", va="top", fontsize=title_size,
                     fontweight="bold", color=color)
        self.ax.text(x + w / 2, y + h - 0.45, "\n".join(lines), ha="center", va="top", fontsize=size,
                     color=INK, linespacing=1.25)

    def wire(self, pts, width=None, wx=None, wy=None, arrow=True, dashed=False, color=WIRE, lw=1.6, label=None,
             lx=None, ly=None, lsize=10, lcolor=NAVY, lha="center", italic=True):
        xs, ys = zip(*pts)
        self.ax.plot(xs, ys, color=color, lw=lw, ls=(0, (4, 3)) if dashed else "-", solid_capstyle="butt")
        if arrow:
            (x0, y0), (x1, y1) = pts[-2], pts[-1]
            self.ax.annotate("", xy=(x1, y1), xytext=(x0 + 0.92 * (x1 - x0), y0 + 0.92 * (y1 - y0)),
                             arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.22", color=color, lw=lw))
        if width is not None:                                      # bus slash + width
            self.ax.plot([wx - 0.05, wx + 0.05], [wy - 0.07, wy + 0.07], color=color, lw=1.2)
            self.ax.text(wx + 0.02, wy + 0.1, width, fontsize=9.5, color=GREY, ha="center", va="bottom")
        if label:
            self.ax.text(lx, ly, label, fontsize=lsize, color=lcolor, ha=lha, va="center",
                         style="italic" if italic else "normal")

    def port(self, x, y, text, right=False, w=1.05, h=0.34):
        if right:
            pts = [(x, y - h / 2), (x + w - 0.15, y - h / 2), (x + w, y), (x + w - 0.15, y + h / 2), (x, y + h / 2)]
        else:
            pts = [(x, y - h / 2), (x + w - 0.15, y - h / 2), (x + w, y), (x + w - 0.15, y + h / 2), (x, y + h / 2)]
        self.ax.add_patch(Polygon(pts, closed=True, fc="white", ec=WIRE, lw=1.3))
        self.ax.text(x + (w - 0.15) / 2, y, text, ha="center", va="center", fontsize=10.5, fontweight="bold", color=INK)

    def dot(self, x, y):
        self.ax.plot([x], [y], "o", color=WIRE, ms=4.5)

    def legend(self, items, y, note):
        x = 0.35
        for name, c in items:
            self.ax.add_patch(Rectangle((x, y - 0.09), 0.26, 0.18, fc=tint(c, 0.3), ec=c, lw=1.4))
            self.ax.text(x + 0.34, y, name, va="center", fontsize=10.5, color=INK)
            x += 0.34 + 0.085 * len(name) + 0.35
        self.ax.text(0.35, y - 0.36, note, fontsize=10.5, color=GREY, style="italic", va="center")


def rtl_schematic():
    c = Canvas(12.4, 5.9)
    ax = c.ax
    ax.add_patch(Rectangle((1.35, 1.0), 9.6, 4.7, fc="none", ec="#8A8F98", lw=1.2, ls=(0, (6, 4))))
    ax.text(1.5, 5.55, "pain_classifier_top   (programmable logic, 50 MHz clock)", fontsize=11, color=GREY,
            style="italic", va="center")
    c.port(0.05, 3.75, "Cz, C3, C4", w=1.0)
    c.port(0.05, 3.1, "s_valid", w=1.0)
    c.port(0.05, 2.45, "s_trigger", w=1.0)
    c.block(1.6, 2.55, 1.3, 1.6, "Raw buffer", ["circular RAM", "4096 × 60 b", "(BRAM)"], TEAL)
    c.block(3.55, 2.3, 1.75, 2.1, "filtfilt_engine", ["4 biquads (DF2T)", "1 shared 48×36", "multiplier", "forward + reverse", "pass (zero phase)"], NAVY)
    c.block(5.95, 2.55, 1.15, 1.6, "Buffers", ["A and B", "2 × 2048", "× 24 b (BRAM)"], TEAL)
    c.block(7.45, 2.3, 1.5, 2.1, "feature_engine", ["window sums,", "N2 / P2 peaks,", "band power,", "Hjorth, coupling", "→ 16 (A, B) pairs"], FOREST, size=10.3)
    c.block(9.35, 2.55, 1.45, 1.6, "quantizer", ["binary search", r"A·2$^{40}$ ≥ C·B", "→ 16 codes × 8 b"], RUST, size=10.3)
    c.block(9.35, 1.15, 1.45, 1.05, "classifier", ["48 MACs + argmax"], OCHRE, size=10.3)
    c.block(3.75, 4.62, 1.35, 0.8, "coef ROM", ["6 bands × 4 SOS"], OLIVE, title_size=11, size=10)
    c.block(9.4, 4.62, 1.35, 0.8, "threshold ROM", ["16 × 255 values"], OLIVE, title_size=11, size=10)
    c.wire([(4.42, 4.62), (4.42, 4.4)])
    c.wire([(10.07, 4.62), (10.07, 4.15)])
    # inputs
    c.wire([(1.05, 3.75), (1.6, 3.75)], width="60", wx=1.18, wy=3.75)
    c.wire([(1.05, 3.1), (1.6, 3.1)])
    c.wire([(1.05, 2.45), (1.28, 2.45), (1.28, 1.5), (1.6, 1.5)])
    # datapath
    c.wire([(2.9, 3.6), (3.55, 3.6)], width="60", wx=3.22, wy=3.6, label="samples", lx=3.22, ly=4.0, lsize=10)
    c.wire([(3.55, 2.8), (2.9, 2.8)], width="12", wx=3.22, wy=2.8, label="address", lx=3.22, ly=2.55, lsize=10)
    c.wire([(5.3, 3.6), (5.95, 3.6)], width="24", wx=5.62, wy=3.6, label="filtered", lx=5.62, ly=4.0, lsize=10)
    c.wire([(5.3, 2.8), (5.95, 2.8)], width="11", wx=5.62, wy=2.8, label="address", lx=5.62, ly=2.55, lsize=10)
    c.wire([(7.1, 3.35), (7.45, 3.35)], width="24", wx=7.27, wy=3.35)
    c.wire([(8.95, 3.65), (9.35, 3.65)], width="72", wx=9.15, wy=3.65, label="A", lx=9.15, ly=4.05, lsize=10.5)
    c.wire([(8.95, 3.0), (9.35, 3.0)], width="72", wx=9.15, wy=3.0, label="B", lx=9.15, ly=2.72, lsize=10.5)
    c.wire([(10.07, 2.55), (10.07, 2.2)])
    ax.plot([10.02, 10.12], [2.31, 2.45], color=WIRE, lw=1.2)
    ax.text(10.17, 2.38, "128", fontsize=9.5, color=GREY, va="center")
    # sequencer
    ax.add_patch(FancyBboxPatch((1.6, 1.15), 7.35, 0.72, boxstyle="round,pad=0,rounding_size=0.06", fc=tint(PLUM), ec=PLUM, lw=1.8))
    ax.text(1.75, 1.66, "Sequencer FSM", fontsize=12.5, fontweight="bold", color=PLUM, va="center")
    ax.text(1.75, 1.33, "IDLE → ARMED (2,000 samples after trigger) → 9 × (FILTER → SCAN) → FINISH → QUANTIZE → CLASSIFY",
            fontsize=10.3, color=INK, va="center")
    kw = dict(dashed=True, color=PLUM, lw=1.3, lsize=9.5, lcolor=PLUM, lha="left")
    c.wire([(2.25, 1.87), (2.25, 2.55)], label="epoch start", lx=2.31, ly=2.2, **kw)
    c.wire([(4.42, 1.87), (4.42, 2.3)], label="start / done", lx=4.48, ly=2.08, **kw)
    c.wire([(8.2, 1.87), (8.2, 2.3)], **kw)
    c.wire([(8.95, 1.5), (9.35, 1.5)], **kw)
    # outputs
    c.wire([(10.8, 3.35), (11.35, 3.35)], width="128", wx=11.17, wy=3.35)
    c.port(11.35, 3.35, "codes", w=1.0)
    c.wire([(10.8, 1.95), (11.35, 1.95)], width="2", wx=11.17, wy=1.95)
    c.port(11.35, 1.95, "class", w=1.0)
    c.wire([(10.8, 1.4), (11.35, 1.4)], width="3×40", wx=11.17, wy=1.4)
    c.port(11.35, 1.4, "logits", w=1.0)
    c.wire([(5.3, 1.15), (5.3, 0.8), (11.35, 0.8)], dashed=True, color=PLUM, lw=1.3)
    c.port(11.35, 0.8, "busy, valid", w=1.05)
    # legend
    x, y = 0.35, 0.3
    for name, col in [("memory (BRAM)", TEAL), ("filter", NAVY), ("feature maths", FOREST), ("quantizer", RUST),
                      ("classifier", OCHRE), ("control (dashed)", PLUM), ("constant ROM", OLIVE)]:
        ax.add_patch(Rectangle((x, y - 0.09), 0.26, 0.18, fc=tint(col, 0.3), ec=col, lw=1.4))
        ax.text(x + 0.34, y, name, va="center", fontsize=10.5, color=INK)
        x += 0.75 + 0.085 * len(name)
    save(c.fig, "rtl_schematic")


def system_diagram():
    c = Canvas(12.4, 4.3)
    ax = c.ax
    c.block(0.15, 1.75, 1.85, 1.6, "EEG amplifier", ["ANT Neuro eego", "64 channels", "(lab, certified)"], NAVY, size=10.5)
    c.block(2.55, 1.75, 1.85, 1.6, "Laptop", ["lsl_bridge.py:", "resample to 1 kHz,", "forward raw frames"], TEAL, size=10.5)
    ax.add_patch(Rectangle((5.42, 0.75), 6.86, 3.3, fc="none", ec="#8A8F98", lw=1.2, ls=(0, (6, 4))))
    ax.text(5.54, 3.88, "Zybo Z7-10  (Zynq-7010)", fontsize=11, color=GREY, style="italic", va="center")
    c.block(5.62, 1.2, 2.75, 2.45, "ARM (PS)", ["arm_chain.c, integer maths:", "average reference (all ch.)", "DC removal, 50 Hz notch", "Cz, C3, C4 → 20-bit", "result queue, sample hash"], FOREST, size=10.5)
    c.block(9.22, 1.2, 2.85, 2.45, "FPGA fabric (PL)", ["pain_axi registers", "pain_classifier_top", "(schematic: next slide)", "LEDs: busy, done, class"], RUST, size=10.5)
    c.wire([(2.0, 2.85), (2.55, 2.85)], label="LSL", lx=2.27, ly=3.1, lsize=10.5)
    c.wire([(4.4, 2.85), (5.62, 2.85)], label="UART, 4 Mbaud", lx=4.92, ly=3.1, lsize=10.5)
    c.wire([(8.37, 2.85), (9.22, 2.85)], width="32", wx=8.8, wy=2.85, label="AXI-Lite", lx=8.8, ly=3.25, lsize=10.5)
    c.wire([(9.22, 1.95), (8.37, 1.95)], label="class, logits", lx=8.8, ly=1.7, lsize=10.5)
    c.wire([(5.62, 1.95), (4.4, 1.95)], label="results", lx=4.92, ly=1.7, lsize=10.5)
    ax.text(2.55, 1.35, "or: replay of recorded EEG", fontsize=10.5, color=GREY, style="italic", va="center")
    ax.text(0.15, 0.3, "The board only receives data. There is no electrical path from the board to the person.",
            fontsize=11, color=GREY, style="italic", va="center")
    save(c.fig, "system_diagram")


def plot_trigger():
    d = J("outputs/causal_filter/causal_filter.json")["gate2_trigger_error_ms_vs_dataset_macro_shipped_model"]
    xs = sorted(int(k) for k in d)
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.axvspan(-50, 100, color="#EEF2F7", lw=0)
    ax.plot(xs, [d[str(x)] for x in xs], color=NAVY, lw=2, marker="o", ms=5)
    ax.axhline(1 / 3, color=BURG, ls="--", lw=1.3)
    ax.text(205, 1 / 3 + 0.003, "chance 0.333", color=BURG, ha="right", va="bottom", fontsize=11)
    ax.plot([0], [d["0"]], "o", color=BURG, ms=7)
    ax.annotate("on time: 0.4384", (0, d["0"]), (-170, 0.452), fontsize=11.5, color=INK,
                arrowprops=dict(arrowstyle="-", color=GREY, lw=0.8))
    ax.text(25, 0.468, "safe band: -50 to +100 ms", ha="center", fontsize=11.5, color=NAVY)
    ax.set_xlabel("trigger error (ms)   (negative = trigger too early)")
    ax.set_ylabel("balanced accuracy, 136 unseen people")
    ax.set_ylim(0.32, 0.475)
    fig.tight_layout()
    save(fig, "trigger_tolerance")


def plot_calibration():
    c = J("outputs/multi_event/multi_event.json")["calibration_controls_three_class"]["dataset_macro"]
    arms = [("ratings only\n(no EEG)", "labels_only"), ("laser setting\nonly", "laser"), ("EEG\n(device model)", "eeg"),
            ("EEG + laser\nsetting", "eeg_laser")]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    w = 0.36
    for i, (lab, k) in enumerate(arms):
        for j, (suf, col) in enumerate([("", PALE), ("+cal", NAVY)]):
            v = c[k + suf]
            ax.bar(i + (j - 0.5) * w, v, w * 0.94, color=col, label=(["before calibration", "after calibration (20 stimuli)"][j] if i == 0 else None))
            ax.text(i + (j - 0.5) * w, v + 0.006, f"{v:.3f}", ha="center", fontsize=10.5, color=INK)
    ax.axhline(1 / 3, color=BURG, ls="--", lw=1.3, label="chance (0.333)")
    ax.set_xticks(range(4), [a for a, _ in arms], fontsize=11)
    ax.set_ylim(0.25, 0.6)
    ax.set_ylabel("three-class balanced accuracy")
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, fontsize=11, loc="upper left")
    fig.tight_layout()
    save(fig, "calibration")


def plot_continuous():
    h = J("outputs/continuous_pain/continuous_pain.json")["held_out"]
    rows = [("EEG, full cap", "eeg_full", NAVY), ("EEG, Cz/C3/C4", "eeg_cz3", TEAL),
            ("clock only (time)", "time_only", "#9AA3AE"), ("heat temperature", "temperature_only", RUST)]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 4.0), sharey=True)
    for ax, key, title in [(axs[0], "frac_beyond_circular_null", "people tracked beyond chance"),
                           (axs[1], "transition_sign_agreement", "right direction at heat changes")]:
        v = [h[k]["summary"][key] for _, k, _ in rows]
        ax.barh(range(4), v, color=[r[2] for r in rows], height=0.62)
        for i, x in enumerate(v):
            ax.text(x + 0.02, i, f"{x:.2f}", va="center", fontsize=11)
        ax.set_yticks(range(4), [r[0] for r in rows], fontsize=11)
        ax.set_xlim(0, 1.15)
        ax.set_title(title, fontsize=12, color=INK)
        ax.grid(axis="y", visible=False)
    axs[0].invert_yaxis()
    fig.tight_layout()
    save(fig, "continuous_pain")


def plot_learning():
    d = J("outputs/learning_curve/learning_curve.json")["curve"]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for k, lab, col, mk in [("linear16", "linear model, 16 features (on the chip)", NAVY, "o"),
                            ("gbm16", "boosted trees, 16 features", RUST, "s"),
                            ("gbm194", "boosted trees, 194 features", FOREST, "^")]:
        pts = sorted(d[k]["by_fraction"].values(), key=lambda p: p["subjects"])
        ax.errorbar([p["subjects"] for p in pts], [p["mean"] for p in pts], yerr=[p["sd"] for p in pts], color=col,
                    lw=2, marker=mk, ms=6, capsize=3, label=lab)
    ax.set_xscale("log", base=2)
    ax.set_xticks([41, 101, 202, 305, 406], ["41", "101", "202", "305", "406"])
    ax.set_xlabel("number of training people")
    ax.set_ylabel("balanced accuracy, 136 unseen people")
    ax.set_ylim(0.38, 0.49)
    ax.legend(frameon=False, fontsize=10.5, loc="upper left")
    fig.tight_layout()
    save(fig, "learning_curve")


def plot_features():
    rows = [("old bands: alpha, beta, theta (36)", 0.4596), ("evoked response only (32)", 0.4711),
            ("delta + gamma only (48)", 0.4715), ("all rebuilt features (194)", 0.4803)]   # RESULTS.md, pooled
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.barh(range(4), [v for _, v in rows], color=[PALE, NAVY, NAVY, NAVY], height=0.6)
    for i, (_, v) in enumerate(rows):
        ax.text(v + 0.0008, i, f"{v:.3f}", va="center", fontsize=11)
    ax.set_yticks(range(4), [r[0] for r in rows], fontsize=11)
    ax.invert_yaxis()
    ax.set_xlim(0.44, 0.49)
    ax.set_xlabel("balanced accuracy on unseen people (pooled, model search stage)")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "feature_rebuild")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    rtl_schematic()
    system_diagram()
    plot_trigger()
    plot_calibration()
    plot_continuous()
    plot_learning()
    plot_features()
