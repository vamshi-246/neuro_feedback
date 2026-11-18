# Unattended work order (written 2026-11-19, for an overnight session)

The user is asleep and cannot answer questions. The laptop stays awake. **No board is
connected** (the first Zybo was dead; a replacement arrives 2026-11-20). Do items 1–6 below
in order, commit each item when its acceptance is met, and finish with a report in
`PLAN.md`'s progress log. Read `CLAUDE.md` and `PLAN.md` first.

## Ground rules (these replace asking the user)

1. **No RTL behaviour changes.** Bit-exactness is the contract.
2. **Never overwrite committed results.** For example, `evaluate_golden.py` writes to
   `outputs/deploy/rtl_golden_validation.json` by default, so pass
   `--out outputs/deploy/rtl_golden_validation_ubuntu.json` and compare the two files.
3. **Python:** use `.venv/bin/python`. This venv uses `--system-site-packages`, has scipy, and
   imports torch and sklearn. A missing package goes into the venv with `.venv/bin/pip install`.
   Never sudo, never system pip.
4. **Blocked items:** anything that needs sudo, the board, or a user decision is logged as
   BLOCKED with the exact reason, then skipped. Move on to the next item and never stop the
   whole run for one item.
5. **Mismatches:** if a number disagrees with a committed one, do not "fix" it by retraining,
   re-splitting or editing expectations. Record both values, investigate for at most
   about 30 min, then log it and move on.
6. **No invented facts.** Don't add literature numbers from memory. The report uses only
   numbers that are already in the repo (PLAN.md §3, `reports/`, `RESULTS.md`,
   `docs/literature_review.md`), each with its source.
7. **Long jobs (more than 2 min):** run them with the Bash tool's `run_in_background` so the
   harness notifies you when they exit. **Do not** use `nohup … &` inside a command: the
   harness then only sees the wrapper exit and you will never be woken. Keep logs in the
   session scratchpad.
8. **Git:** commit locally, one commit per item, with the attribution trailer. Never push.
   Never commit `data_cache/`, `.venv/`, large `.npz` files, or `sim/netlist/`.
9. **Phase 5 is out of scope** (it is T2 and gated). Don't start it.

## Items

### 1. Validate the data pipeline on Ubuntu
Run:

```
.venv/bin/python scripts/hardware/evaluate_golden.py --limit 2 --out <scratch>/eg_smoke.json
```

Fix import or path problems, using rule 3 for packages. Then run the full set to
`outputs/deploy/rtl_golden_validation_ubuntu.json`.

**Accept:** compare against the committed file. It should show `trials` 5722, `subjects` 136,
`class_agreement` 1.0, and both `dataset_macro_*` fields at 0.4384028364271686 (exact match
expected). Also run `.venv/bin/python -m unittest discover tests`. Commit the `_ubuntu.json`
only if it matches; if it doesn't, log it per rule 5.

### 2. Full-validation-set HIL preparation (Phase 4 T1)
Extend `scripts/hardware/hil_host.py` (or add a sibling script) with a mode that streams
**all 5,722 validation trials** (raw Cz/C3/C4 epochs in the RTL input format, signed 20-bit,
LSB 2⁻¹⁰ µV, same scaling as `gen_test_vectors.py`). It must compare each trial's class,
logits and codes against `hw_golden.golden()`, and report dataset-macro balanced accuracy at
the end. Precompute the stream and the expected outputs into a gitignored archive under
`outputs/`. Reuse `hw_common` / `gen_test_vectors.py` code; don't reimplement scaling.

**Accept:**
- the selftest (fake board) passes on the full set, or at least 200 trials if the full set is
  too slow, with the fake board fed by golden;
- the trial count and the accuracy printed by the selftest equal item 1's values;
- `docs/board_bringup.md` has the one command to run on board day.

### 3. Live-paced replay demo, host side (Phase 4 option 3)
Add a host script that streams held-out trials at real **1 kHz** pacing through the same UART
protocol and shows the live state on screen: streaming, waiting for the result, then the
class, the true rating class, and a running tally. A terminal UI is enough. It must have a
`--selftest`/fake-board mode, because no board is connected.

**Accept:**
- it runs in fake mode for 3 trials;
- pacing is measured at about 1,000 samples/s;
- it is documented in `docs/board_bringup.md`.

### 4. Post-synth netlist simulation of the remaining epochs
Only epoch 5 is verified post-synth (see `reports/POST_SYNTH_SIM.md`). Read
`sim/run_netlist_sim.sh` first: it takes `synth|impl [nepochs]` and runs epochs in parallel.
Check that `sim/netlist/post_synth.v` exists; regenerate it with `RTL/gen_netlists.tcl` only
if it is missing. Expect several hours, so start it **first, in the background**, and do
items 1–3 while it runs. The machine has 12 cores and 15 GB RAM; the previous run of 10 in
parallel was fine.

**Accept:**
- all 10 epochs exact on class, logits, codes and trigger-drop, using the same comparison as
  the post-impl run (the inverted B probe is a known, explained artifact);
- `reports/POST_SYNTH_SIM.md` table updated, logs in `reports/sim_logs/`.

### 5. Compile the PS app
`gcc-arm-none-eabi` and `make` are now installed. Run `make -C ps_app`. Fix compile errors
and warnings only.

**Accept:**
- `ps_app/pain_ps.elf` builds, and `arm-none-eabi-size` shows it fits the OCM region in
  `link.ld`;
- `hil_host.py --selftest` still passes;
- `scripts/hardware/load_board.sh` paths still match.

Don't change the UART protocol. If you must, change `main.c`, `hil_host.py` and its fake
board together. Decide on your own whether to commit the `.elf` in `release/`; it is small,
and committing it removes a board-day step.

### 6. Start the report (Phase 6)
Write `docs/report/report.md` in Markdown. The final format is the user's decision later,
so don't produce a .docx. Use PLAN.md Phase 6's outline. Fill the sections whose facts exist
now:
- intro;
- literature and gap (from `docs/literature_review.md`);
- dataset and protocol;
- model;
- hardware architecture;
- verification chain;
- implementation results (from `reports/SUMMARY.md`, `reports/bd/`, `reports/demo/`);
- comparison tables;
- limitations;
- future work.

Put `TODO(board)` placeholders where on-board results go. Every number cites its repo
source (rule 6). Accuracy is **0.4384**, never 0.4459.

## Finish
- Append one progress-log line per item to `PLAN.md`: done, blocked or mismatch, with
  evidence.
- Tick the PLAN checkboxes for the parts that are now done.
- Commit.
- End with a short summary for the user: what passed, what is blocked, and what is waiting
  for the board tomorrow.
