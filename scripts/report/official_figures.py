#!/usr/bin/env python3
"""Figures for the official MTP report (docs/report_official/), drawn from real data.

    .venv/bin/python scripts/report/official_figures.py

Sources (all local):
  outputs/hil_fullset/hil_fullset.npz        the 5,722 validation epochs exactly as streamed to the
                                             board (Cz, C3, C4; LSB 2^-10 uV; trigger at sample 1000),
                                             their labels, the board's classes and 8-bit codes
  outputs/hil_fullset/hil_fullset_board_raw.npz  on-chip latency of every trial
  data_cache/ds005284/*_rerefer.set          full-montage epochs, for the electrode layout and the
                                             scalp maps (needs data_cache/)
  outputs/deploy/deployment_model.json       band edges of the deployed filters
"""
import glob
import json
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, sosfiltfilt, sosfreqz

warnings.filterwarnings("ignore")
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(REPO, "docs", "report_official", "figures")
os.makedirs(OUT, exist_ok=True)

NAVY, NAVY7, STEEL, BURG, FOREST, GREY = "#1B2A41", "#1F4E79", "#3E6A8A", "#9B2C2C", "#2F6B4F", "#8A94A3"
CLS = ["Low (< 4)", "Moderate (4 to < 7)", "High (>= 7)"]
CLS_COL = [STEEL, "#C08A2E", BURG]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 10, "axes.titleweight": "bold",
                     "savefig.bbox": "tight", "savefig.dpi": 200})
FS = 1000
BANDS = {"ERP 1-30 Hz": (1, 30), "delta 1-4 Hz": (1, 4), "theta 4-8 Hz": (4, 8),
         "beta 13-30 Hz": (13, 30), "gamma 30-45 Hz": (30, 45), "broadband 1-45 Hz": (1, 45)}


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    fig.savefig(os.path.join(OUT, name + ".png"))
    plt.close(fig)
    print("wrote", name)


def bp(lo, hi):
    return butter(4, [lo, hi], btype="bandpass", fs=FS, output="sos")


D = np.load(os.path.join(REPO, "outputs", "hil_fullset", "hil_fullset.npz"))
X = D["x"].astype(np.float64) / 1024.0            # uV, (trials, 3, 3000), trigger at 1000
LAB, CLSN, DS = D["label"], D["cls_native"], D["dataset"]
T = (np.arange(3000) - 1000) / FS


# ---------------------------------------------------------------- 1. grand-average evoked response
def fig_erp():
    sos = bp(1, 30)
    e = sosfiltfilt(sos, X, axis=-1)
    e -= e[:, :, 500:1000].mean(axis=-1, keepdims=True)        # 0.5 s pre-stimulus baseline
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5), sharey=True)
    for ci, ch in enumerate(["Cz", "C3", "C4"]):
        ax = axs[ci]
        ax.axvspan(150, 300, color=BURG, alpha=.07); ax.axvspan(300, 550, color=FOREST, alpha=.07)
        for k in range(3):
            m = e[LAB == k, ci].mean(0)
            ax.plot(T * 1000, m, color=CLS_COL[k], lw=1.4, label=CLS[k])
        ax.axvline(0, color=GREY, ls="--", lw=.8); ax.axhline(0, color=GREY, lw=.5)
        ax.set_xlim(-200, 1000); ax.set_title(ch); ax.set_xlabel("time after laser (ms)")
        if ci == 0:
            ax.set_ylabel("amplitude (uV)")
    axs[0].legend(frameon=False, fontsize=6.5, loc="lower right")
    ymin, ymax = axs[0].get_ylim()
    for ax in axs:
        ax.text(225, ymin * .92, "N2", ha="center", color=BURG, fontsize=8, fontweight="bold")
        ax.text(425, ymax * .88, "P2", ha="center", color=FOREST, fontsize=8, fontweight="bold")
    fig.suptitle("Grand-average laser-evoked response, 136 validation subjects (5,722 trials)", fontsize=9.5, y=1.03)
    save(fig, "erp_by_class")
    # numbers for the text
    cz = e[:, 0]
    out = {}
    for k in range(3):
        m = cz[LAB == k].mean(0)
        n2 = m[1150:1300].min(); p2 = m[1300:1550].max()
        out[CLS[k]] = {"N2": round(float(n2), 2), "P2": round(float(p2), 2), "N2P2": round(float(p2 - n2), 2),
                       "n": int((LAB == k).sum())}
    json.dump(out, open(os.path.join(OUT, "erp_by_class.json"), "w"), indent=1)


# ---------------------------------------------------------------- 2. one real epoch through the filters
def fig_single_trial():
    # a clear High trial from ds005473 with a visible response
    idx = np.where((LAB == 2) & (DS == "ds005473") & (CLSN == 2))[0]
    sos = bp(1, 30)
    amp = [np.ptp(sosfiltfilt(sos, X[i, 0])[1150:1550]) for i in idx[:200]]
    i = idx[int(np.argsort(amp)[len(amp) // 2 + len(amp) // 4])]
    x = X[i, 0]
    rows = [("input (Cz, as received by the core)", None, GREY)] + [
        (n, b, c) for (n, b), c in zip(BANDS.items(), [NAVY7, NAVY7, STEEL, FOREST, BURG, GREY])]
    fig, axs = plt.subplots(len(rows), 1, figsize=(7.2, 6.4), sharex=True)
    for ax, (name, b, col) in zip(axs, rows):
        y = x - x[500:1000].mean() if b is None else sosfiltfilt(bp(*b), x)
        ax.plot(T * 1000, y, color=col, lw=.9)
        ax.axvline(0, color=BURG, ls="--", lw=.8)
        ax.axvspan(0, 300, color=NAVY7, alpha=.06); ax.axvspan(300, 600, color=FOREST, alpha=.06)
        ax.set_ylabel("uV", fontsize=7); ax.tick_params(labelsize=7)
        ax.text(0.005, .82, name, transform=ax.transAxes, fontsize=8, fontweight="bold", color=col)
    axs[-1].set_xlabel("time after laser (ms)"); axs[-1].set_xlim(-1000, 2000)
    axs[0].set_title(f"One validation epoch ({DS[i]}, rated High) and the six zero-phase filter outputs", fontsize=9.5)
    save(fig, "single_trial_bands")


# ---------------------------------------------------------------- 3. filter responses
def fig_filters():
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    for (name, (lo, hi)), c in zip(BANDS.items(), [NAVY, NAVY7, STEEL, FOREST, BURG, GREY]):
        w, h = sosfreqz(bp(lo, hi), worN=8192, fs=FS)
        ax.plot(w, 20 * np.log10(np.abs(h) ** 2 + 1e-12), color=c, lw=1.4, label=name)   # |H|^2: forward + reverse
    ax.set_xscale("log"); ax.set_xlim(0.3, 200); ax.set_ylim(-60, 3)
    ax.set_xlabel("frequency (Hz)"); ax.set_ylabel("gain (dB)")
    ax.axvline(50, color=GREY, ls=":", lw=.8); ax.text(52, -55, "50 Hz mains", fontsize=7, color=GREY)
    ax.legend(frameon=False, fontsize=7, ncol=2, loc="lower center")
    ax.set_title("The six band filters (4th-order Butterworth, applied forward and backward)")
    save(fig, "filter_responses")


# ---------------------------------------------------------------- 4. confusion matrix + per-dataset accuracy
def bal(y, p):
    return np.mean([np.mean(p[y == k] == k) for k in np.unique(y)])


def fig_results():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1, 1.5]})
    cm = np.array([[np.sum((LAB == t) & (CLSN == p)) for p in range(3)] for t in range(3)])
    cmn = cm / cm.sum(1, keepdims=True)
    a1.imshow(cmn, cmap="Blues", vmin=0, vmax=.8)
    for t in range(3):
        for p in range(3):
            a1.text(p, t, f"{cmn[t, p]*100:.0f}%\n({cm[t, p]})", ha="center", va="center", fontsize=7.5,
                    color="white" if cmn[t, p] > .45 else NAVY)
    a1.set_xticks(range(3), ["Low", "Mod.", "High"]); a1.set_yticks(range(3), ["Low", "Mod.", "High"])
    a1.set_xlabel("predicted by the chip"); a1.set_ylabel("rated by the person")
    a1.set_title("Confusion matrix (row %)")
    for s in a1.spines.values():
        s.set_visible(False)
    names = sorted(set(DS))
    acc = [bal(LAB[DS == n], CLSN[DS == n]) for n in names]
    ntr = [int((DS == n).sum()) for n in names]
    a2.bar(range(len(names)), acc, color=[NAVY7 if a >= 1 / 3 else BURG for a in acc])
    a2.axhline(1 / 3, color=BURG, ls="--", lw=1, label="chance 0.333")
    a2.axhline(np.mean(acc), color=FOREST, lw=1, label=f"dataset-macro {np.mean(acc):.4f}")
    a2.legend(frameon=False, fontsize=7, loc="upper left")
    a2.set_xticks(range(len(names)), [n.replace("ds00", "") + f"\n{t}" for n, t in zip(names, ntr)], fontsize=7)
    a2.set_ylabel("balanced accuracy"); a2.set_ylim(0, .78)
    a2.set_title("Per dataset (label: dataset id / trials)")
    save(fig, "results_confusion_perdataset")
    json.dump({"confusion": cm.tolist(), "per_dataset": dict(zip(names, [round(a, 4) for a in acc])),
               "macro": float(np.mean(acc))}, open(os.path.join(OUT, "results.json"), "w"), indent=1)


# ---------------------------------------------------------------- 5. on-chip latency
def fig_latency():
    r = np.load(os.path.join(REPO, "outputs", "hil_fullset", "hil_fullset_board_raw.npz"))
    lat = r["latency"] / 50e6 * 1000
    fig, ax = plt.subplots(figsize=(4.2, 2.2))
    ax.hist(lat, bins=40, color=NAVY7)
    ax.ticklabel_format(useOffset=False, style="plain", axis="x")
    ax.set_xlabel("processing time on the chip (ms, 50 MHz)"); ax.set_ylabel("trials")
    ax.set_title(f"All 5,722 trials: {lat.min():.3f} to {lat.max():.3f} ms")
    save(fig, "board_latency")


# ---------------------------------------------------------------- 6. electrode layout and scalp maps
def fig_scalp():
    import mne
    files = sorted(glob.glob(os.path.join(REPO, "data_cache", "ds005284", "sub-*_rerefer.set")))
    evs = []
    for f in files:
        try:
            ep = mne.io.read_epochs_eeglab(f, verbose=False)
        except Exception:
            continue
        ep.rename_channels({c: c.capitalize() if len(c) <= 2 else c[:-1].capitalize() + c[-1].lower() for c in ep.ch_names})
        mont = mne.channels.make_standard_montage("standard_1005")
        lut = {c.lower(): c for c in mont.ch_names}
        ep.rename_channels({c: lut.get(c.lower(), c) for c in ep.ch_names})
        ep.pick([c for c in ep.ch_names if c in mont.ch_names])
        ep.set_montage(mont, verbose=False)
        ep.filter(1, 30, verbose=False, method="iir", iir_params=dict(order=4, ftype="butter"), phase="zero")
        ep.apply_baseline((-0.5, 0), verbose=False)
        evs.append(ep.average())
    ga = mne.grand_average(evs)
    info = ga.info
    print("scalp maps from", len(evs), "subjects of ds005284;", len(ga.ch_names), "channels")
    # electrode layout (2-D positions from the standard montage, head drawn by hand)
    from mne.channels.layout import _find_topomap_coords
    from matplotlib.patches import Circle, Polygon
    pos = _find_topomap_coords(info, picks=list(range(len(ga.ch_names))))
    rad = np.max(np.hypot(pos[:, 0], pos[:, 1])) * 1.08
    fig, ax = plt.subplots(figsize=(3.8, 3.9))
    ax.add_patch(Circle((0, 0), rad, fc="#F4EFE9", ec=NAVY, lw=1.6))
    ax.add_patch(Polygon([[-.09 * rad, .995 * rad], [0, 1.13 * rad], [.09 * rad, .995 * rad]], fc="#F4EFE9", ec=NAVY, lw=1.6))
    for sx in (-1, 1):
        ax.add_patch(matplotlib.patches.Ellipse((sx * 1.04 * rad, 0), .1 * rad, .3 * rad, fc="#F4EFE9", ec=NAVY, lw=1.4))
    ax.plot([0, 0], [-rad, rad], color=GREY, lw=.5, ls=":"); ax.plot([-rad, rad], [0, 0], color=GREY, lw=.5, ls=":")
    for (x0, y0), n in zip(pos, ga.ch_names):
        key = n in ("Cz", "C3", "C4")
        ax.plot(x0, y0, "o", ms=10 if key else 4.2, mfc=BURG if key else "white", mec=BURG if key else NAVY7, mew=.9)
        ax.text(x0, y0 - (.075 if key else .05) * rad, n, ha="center", va="top", fontsize=8.5 if key else 5,
                color=BURG if key else NAVY, fontweight="bold" if key else "normal")
    ax.text(0, 1.2 * rad, "nose", ha="center", fontsize=7, color=GREY)
    ax.set_xlim(-1.2 * rad, 1.2 * rad); ax.set_ylim(-1.12 * rad, 1.28 * rad); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(f"{len(ga.ch_names)}-channel cap (ds005284, 10-10 system)\nred: Cz, C3, C4 used by the device", fontsize=9)
    save(fig, "electrode_layout")
    # scalp maps through time
    times = [0.10, 0.17, 0.22, 0.30, 0.40, 0.50, 0.70]
    fig = ga.plot_topomap(times=times, ch_type="eeg", show=False, contours=6, cmap="RdBu_r", size=1.15,
                          colorbar=True, time_unit="ms")
    fig.suptitle(f"Grand-average scalp potential after the laser ({len(evs)} subjects, ds005284, 1-30 Hz)", fontsize=9.5)
    save(fig, "scalp_maps")
    # Cz waveform with all channels faint (butterfly)
    fig, ax = plt.subplots(figsize=(6.4, 2.4))
    tt = ga.times * 1000
    for k, ch in enumerate(ga.ch_names):
        ax.plot(tt, ga.data[k] * 1e6, color=GREY, lw=.4, alpha=.5)
    for ch, col in [("Cz", BURG), ("C3", STEEL), ("C4", NAVY7)]:
        ax.plot(tt, ga.data[ga.ch_names.index(ch)] * 1e6, color=col, lw=1.6, label=ch)
    ax.axvline(0, color=GREY, ls="--", lw=.8); ax.set_xlim(-200, 1000)
    ax.set_xlabel("time after laser (ms)"); ax.set_ylabel("uV"); ax.legend(frameon=False, fontsize=7)
    ax.set_title("All channels (grey) and the three device channels")
    save(fig, "butterfly")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        for f in sys.argv[1:]:
            globals()[f]()
        raise SystemExit
    fig_erp()
    fig_single_trial()
    fig_filters()
    fig_results()
    fig_latency()
    fig_scalp()
