# Phase 1: synthesis + implementation summary

Part `xc7z010clg400-1`, Vivado 2024.2, `pain_classifier_top`, out-of-context (no I/O buffers;
the core has about 250 I/O bits, more than the package can pin out, and is wrapped for the board
in Phase 2). Clock constraint 50 MHz (20 ns). Routed with default strategies. Reproduce:
`cd RTL && vivado -mode batch -source synth_vivado.tcl` (optional `-tclargs <part> <period_ns>`).

| Metric | Value |
|---|---|
| Slice LUT | 5,323 / 17,600 (30.2 %); 5,147 logic + 176 as memory |
| Slice FF | 5,031 / 35,200 (14.3 %) |
| BRAM | 22.5 tiles / 60 (20 RAMB36 + 5 RAMB18) |
| DSP48 | 10 / 80 (Vivado inferred these from the multipliers; none were instantiated by hand) |
| Latches | 0 |
| Timing @ 50 MHz | met: WNS +7.279 ns, WHS +0.070 ns, 0 failing endpoints |
| Fmax (estimated) | about 78 MHz (1 / (20 - 7.279 ns)); out-of-context, so wrapper and I/O may lower it |
| Power (vectorless) | 0.148 W total: 0.057 W dynamic + 0.091 W static; confidence Medium |
| Latency | 2.31 M cycles = 46 ms @ 50 MHz after the 2 s post-stimulus window (from RTL sim, `RTL_REPORT.md`; not re-measured here) |

Notes:
- RTL not modified. Only `RTL/synth_vivado.tcl` changed (OOC mode, reports to `reports/`, `report_power`,
  `report_drc`, relative `$readmemh` paths because `-generic` cannot carry a path containing spaces).
- All four ROM `.mem` files read successfully at synthesis.
- Post-synthesis functional simulation not done yet.
