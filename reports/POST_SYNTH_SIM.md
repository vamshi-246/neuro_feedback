# Post-synthesis / post-implementation functional simulation (Vivado xsim 2024.2)

Netlists written by `RTL/gen_netlists.tcl` (`write_verilog -mode funcsim`, hierarchy kept, out-of-context,
xc7z010clg400-1, 50 MHz constraint); run by `sim/run_netlist_sim.sh synth|impl [n]` with
`Testbench/tb_netlist_top.v` (same checks as the RTL system testbench; reset held 300 ns because Vivado's
GSR pulse lasts 100 ns). ROM contents are baked into the netlist, so this also tests the ROM initialisation.
Each epoch: 3000 streamed samples, trigger at sample 1000, filler samples while busy, one stray trigger that
must be dropped, then class, 3 logits, 16 codes and 16 (A, B) pairs against the golden model.

| Netlist | Epochs | Class | Logits (3) | Codes (16) | Stray trigger dropped | A (16) | B (16) | Latency (cycles) |
|---|---|---|---|---|---|---|---|---|
| Post-synthesis | **5 only** | exact | exact | exact | yes | exact | exact | 2,305,032 |
| Post-implementation (routed) | 0-9 | exact, 10/10 | exact, 10/10 | exact, 10/10 | yes, 10/10 | exact, 10/10 | complement, see below | 2,305,032 - 2,305,544 |

**B probe in the routed netlist.** The testbench reads (A, B) from `u_fe.a_out/b_out` through the select port.
In the routed netlist all 160 B reads (10 epochs x 16) equal the *bitwise complement* of the golden B, and all
160 A reads are exact. This is consistent with Vivado storing B inverted and absorbing the inversion downstream;
it is unsurprising that the 16 codes, which are computed from B, are exact in every epoch. The testbench prints
FAIL for these because it compares B literally; the functional outputs (class, logits, codes) have zero mismatches
(checked by script over all logs in `sim_logs/`). Not re-run with a polarity-aware B check, so treat the B row as
"explained by evidence", not "proven equal".

**Not covered:** post-synthesis epochs 0-4 and 6-9 (an earlier 10-process run shared one `xsim.dir`, so all ten
processes simulated epoch 5 only; fixed in `run_netlist_sim.sh`); SDF timing simulation (`post_impl.sdf` is
generated but not simulated); the RTL itself passed all 10 epochs earlier (`RTL_REPORT.md`).
Speed: about 2.5 h for 10 parallel epochs on 12 cores.
