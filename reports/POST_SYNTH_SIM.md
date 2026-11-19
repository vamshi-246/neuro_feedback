# Post-synthesis / post-implementation functional simulation (Vivado xsim 2024.2)

Netlists written by `RTL/gen_netlists.tcl` (`write_verilog -mode funcsim`, hierarchy kept, out-of-context,
xc7z010clg400-1, 50 MHz constraint); run by `sim/run_netlist_sim.sh synth|impl [n]` with
`Testbench/tb_netlist_top.v` (same checks as the RTL system testbench; reset held 300 ns because Vivado's
GSR pulse lasts 100 ns). ROM contents are baked into the netlist, so this also tests the ROM initialisation.
Each epoch: 3000 streamed samples, trigger at sample 1000, filler samples while busy, one stray trigger that
must be dropped, then class, 3 logits, 16 codes and 16 (A, B) pairs against the golden model.

| Netlist | Epochs | Class | Logits (3) | Codes (16) | Stray trigger dropped | A (16) | B (16) | Latency (cycles) |
|---|---|---|---|---|---|---|---|---|
| Post-synthesis | 0-9 | exact, 10/10 | exact, 10/10 | exact, 10/10 | yes, 10/10 | exact, 10/10 | exact, 10/10 | 2,305,032 - 2,305,544 |
| Post-implementation (routed) | 0-9 | exact, 10/10 | exact, 10/10 | exact, 10/10 | yes, 10/10 | exact, 10/10 | complement, see below | 2,305,032 - 2,305,544 |

**B probe in the routed netlist (explained, netlist inspected).** The testbench reads (A, B) from
`u_fe.a_out/b_out` through the select port. In the routed netlist all 160 B reads (10 epochs x 16) are the
bitwise complement of the golden B; all 160 A reads are exact. Cause, found by inspecting the netlists:
the 72 final LUT6 cells driving `feature_engine/b_out[0..71]` have an INIT table that is the exact 64-bit
complement of the post-synthesis one in 72 of 72 cells (e.g. `64'h8B88888888888888` after synthesis,
`64'h7477777777777777` after implementation; none identical, none other). So `opt_design`/`place_design`
changed the polarity of this internal hierarchical port, compensating in the consumer (`threshold_quantizer`).
The routed netlist's primary outputs are unaffected: class, logits, 16 codes and trigger-drop have zero
mismatches in all 10 epochs (checked by script over `sim_logs/`), and the codes are computed from B.
The testbench prints FAIL because it compares B literally. A polarity-aware re-run was not done, and the
consumer-side compensation was not inspected line by line; the exact-code result is the evidence for it.

**Post-synthesis, all 10 epochs (2026-11-19).** `bash sim/run_netlist_sim.sh synth 10` with the fixed script (one
`xsim.dir` copy per epoch), 10 parallel processes, 174 min wall on 12 cores. Every epoch prints `0 mismatches` and
PASS; the testbench's mismatch count covers the 16 A, 16 B, 16 codes, 3 logits, class and the stray-trigger drop.
Classes 2 1 2 0 2 1 2 0 2 0, equal to `sim/exp_cls.mem`; latencies equal the post-implementation run epoch for epoch.
B is exact here, which confirms that the B complement seen in the routed netlist is introduced after synthesis
(opt/place), as the LUT INIT comparison above shows. Logs: `sim_logs/postsynth_top_ep0.log` ... `ep9.log` (the
earlier `postsynth_epoch5.log` is kept as it was).

**Not covered:** SDF timing simulation (`post_impl.sdf` is
generated but not simulated); the RTL itself passed all 10 epochs earlier (`RTL_REPORT.md`).
Speed: about 2.5 h for 10 parallel epochs on 12 cores.
