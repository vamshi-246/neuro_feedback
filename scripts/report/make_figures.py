#!/usr/bin/env python3
"""Report figures, drawn only from committed result JSONs (no retyped numbers).

    .venv/bin/python scripts/report/make_figures.py      # -> docs/report/figures/*.png
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(REPO, "docs", "report", "figures")
S1, S2, S3, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984"
INK, INK2 = "#0b0b0b", "#52514e"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#c9c8c2",
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#ecebe6", "grid.linewidth": 0.8, "axes.axisbelow": True})


def load(p):
    return json.load(open(os.path.join(REPO, p)))


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=200)
    plt.close(fig)


def chance(ax, y, label="chance"):
    ax.axhline(y, color=GREY, lw=1, ls="--")
    ax.text(ax.get_xlim()[1], y, f" {label} {y:.3f}", color=INK2, va="center", ha="left", fontsize=8)


def trigger_tolerance():
    d = load("outputs/causal_filter/causal_filter.json")
    v = d["gate2_trigger_error_ms_vs_dataset_macro_shipped_model"]
    t = d["gate2_same_on_training_subjects (consistency check; shipped model was fit on them)"]
    xs = sorted(int(k) for k in v)
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.axvspan(-50, 100, color="#e8f1fc", lw=0)
    ax.text(25, 0.47, "tolerated: about -50 to +100 ms", ha="center", color=INK2, fontsize=8)
    ax.plot(xs, [v[str(x)] for x in xs], color=S1, lw=2, marker="o", ms=5, label="validation (136 unseen subjects)")
    ax.plot(xs, [t[str(x)] for x in xs], color=S2, lw=2, marker="o", ms=5, label="training subjects")
    ax.set_xlabel("trigger error (ms; negative = trigger early)")
    ax.set_ylabel("dataset-macro balanced accuracy")
    ax.set_ylim(0.355, 0.475)
    ax.set_ylim(0.355, 0.48)
    ax.legend(frameon=False, fontsize=8, loc="lower right", bbox_to_anchor=(1.0, 0.12))
    save(fig, "trigger_tolerance.png")


def learning_curve():
    d = load("outputs/learning_curve/learning_curve.json")["curve"]
    names = {"linear16": ("linear head, 16 features (the device)", S1),
             "gbm16": ("gradient boosting, 16 features", S2),
             "gbm194": ("gradient boosting, 194 features", S3)}
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    for k, (lab, c) in names.items():
        pts = sorted(d[k]["by_fraction"].values(), key=lambda p: p["subjects"])
        ax.errorbar([p["subjects"] for p in pts], [p["mean"] for p in pts], yerr=[p["sd"] for p in pts],
                    color=c, lw=2, marker="o", ms=5, capsize=3, label=lab)
    ax.set_xscale("log", base=2)
    ax.set_xticks([41, 101, 202, 305, 406], ["41", "101", "202", "305", "406"])
    ax.set_xlabel("training subjects (log scale)")
    ax.set_ylabel("dataset-macro balanced accuracy")
    ax.set_ylim(0.32, 0.47)
    chance(ax, 1 / 3)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    save(fig, "learning_curve.png")


def calibration():
    c = load("outputs/multi_event/multi_event.json")["calibration_controls_three_class"]["dataset_macro"]
    arms = [("rating prior\nonly", "labels_only"), ("laser\nsetting", "laser"), ("EEG\n(device head)", "eeg"),
            ("EEG +\nlaser setting", "eeg_laser")]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    w = 0.36
    for i, (lab, k) in enumerate(arms):
        for j, (suf, col, name) in enumerate([("", "#a9c8ef", "uncalibrated"), ("+cal", S1, "bias-calibrated (20 trials)")]):
            val = c[k + suf]
            ax.bar(i + (j - 0.5) * w, val, w * 0.92, color=col, label=name if i == 0 else None)
            ax.text(i + (j - 0.5) * w, val + 0.005, f"{val:.3f}", ha="center", fontsize=7.5, color=INK)
    ax.set_xticks(range(len(arms)), [a for a, _ in arms], fontsize=8.5)
    ax.set_ylim(0.25, 0.6)
    ax.set_ylabel("three-class balanced (dataset-macro)")
    chance(ax, 1 / 3)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    save(fig, "calibration.png")


def continuous():
    h = load("outputs/continuous_pain/continuous_pain.json")["held_out"]
    rows = [("EEG, full cap", "eeg_full", S1), ("EEG, Cz/C3/C4", "eeg_cz3", S3),
            ("clock (time in run)", "time_only", GREY), ("thermode temperature", "temperature_only", S2)]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
    for ax, key, title in [(axes[0], "frac_beyond_circular_null", "subjects beyond circular-shift null"),
                           (axes[1], "transition_sign_agreement", "right direction at level changes")]:
        vals = [h[k]["summary"][key] for _, k, _ in rows]
        ax.barh(range(len(rows)), vals, color=[c for *_, c in rows], height=0.6)
        for i, v in enumerate(vals):
            ax.text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=8, color=INK)
        ax.set_yticks(range(len(rows)), [r[0] for r in rows] if ax is axes[0] else [""] * len(rows), fontsize=8.5)
        ax.invert_yaxis()
        ax.set_xlim(0, 1.12)
        ax.set_title(title, fontsize=9, color=INK)
        ax.grid(axis="y", visible=False)
    fig.suptitle("ds008349, 31 held-out people, causal, no calibration", fontsize=9, color=INK2)
    save(fig, "continuous_pain.png")


def causal_gate1():
    g = load("outputs/causal_filter/causal_filter.json")["gate1_causal_filter_dataset_macro_validation"]
    rows = [("zero-phase (shipped)", "zero_phase, shipped model (must be 0.4384)", GREY),
            ("causal, shipped weights", "causal, shipped model (no retrain)", S2),
            ("causal, head refit", "causal, refit (ROM-only)", "#a9c8ef"),
            ("causal, windows +120 ms, refit", "causal + global shift D=120 ms (D picked on training), refit", S1),
            ("causal, per-band delay, refit", "causal + per-band delay advance, refit", S1)]
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    vals = [g[k] for _, k, _ in rows]
    ax.barh(range(len(rows)), vals, color=[c for *_, c in rows], height=0.6)
    for i, v in enumerate(vals):
        ax.text(v + 0.002, i, f"{v:.4f}", va="center", fontsize=8, color=INK)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0.33, 0.46)
    ax.set_xlabel("dataset-macro balanced accuracy (validation)")
    ax.grid(axis="y", visible=False)
    save(fig, "causal_filters.png")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for f in (trigger_tolerance, learning_curve, calibration, continuous, causal_gate1):
        f()
    print("figures in", OUT)
