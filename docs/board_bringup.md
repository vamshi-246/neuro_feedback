# Board bring-up runbook (Zybo Z7-10, Route P)

**Route P ran on the replacement Zybo Z7-10 on 2026-11-20**: 10/10 committed epochs bit-exact, the full validation
set 5,722/5,722 bit-exact (dataset-macro 0.4395 on the board window), live 1 kHz replay 10/10. Logs in
`reports/board/`, summary in `outputs/hil_fullset/hil_fullset_board.json`. UART was `/dev/ttyUSB1`; `/dev/ttyUSB*` are
already `crw-rw-rw-` and the user is in `dialout`. Route F (below) is built and simulated but has not been run on
the board.

Artifacts (committed in `release/`): `pain_z7.bit`, `pain_z7.xsa`, `ps7_init.tcl`.
Rebuild: `vivado -mode batch -source vivado/build_bd.tcl` (about 5 min; reports go to `reports/bd/`).
Design: Zynq PS7 (Digilent preset, FCLK0 = 50 MHz) -> AXI-Lite -> `pain_axi` at **0x40000000** (4 KB) -> `pain_classifier_top`.
LEDs: led0 = busy, led1 = result done, led3:2 = class (0 Low, 1 Moderate, 2 High).

## One-time PC setup
1. `getent group dialout` must list your user (log out and in after `usermod`). The Zybo shows two serial ports; the PS UART is
   usually `/dev/ttyUSB1` (check `dmesg` after plugging in).
2. Cable drivers: udev rules for Digilent/Xilinx USB are already installed. Replug the cable after any rule change.
3. PS app: `gcc-arm-none-eabi` and `make` are installed (2026-11-19); `make -C ps_app` builds `ps_app/pain_ps.elf`
   (4,608 B text, no warnings). A prebuilt, board-verified copy is committed as `release/pain_ps.elf`
   (2026-11-20, ARM-chain build), which `load_board.sh` uses if `ps_app/pain_ps.elf` is absent.
4. `python3 -c "import serial"` works already (pyserial 3.5; also importable from `.venv/bin/python`).

## Run
```
source /tools/Xilinx/Vivado/2024.2/settings64.sh
bash scripts/hardware/load_board.sh                      # bitstream + PS init + PS app
python3 scripts/hardware/hil_host.py --port /dev/ttyUSB1  # 10 epochs, PASS/FAIL, latency from the on-chip counter
```
No board: `python3 scripts/hardware/hil_host.py --selftest` exercises the host logic against a fake PS (protocol,
packing, comparison only).

### Full validation set on silicon (Phase 4, T1): the one command
```
.venv/bin/python scripts/hardware/hil_fullset.py run --port /dev/ttyUSB1
```
Streams all 5,722 validation trials (136 unseen subjects), checks class + 3 logits + 16 codes of every trial against
the golden model, prints dataset-macro balanced accuracy, writes `outputs/hil_fullset/hil_fullset_board.json`
(small; commit it). About 0.36 s of UART per trial at 921600 baud, so expect roughly 35-40 min. Add `--limit 200`
for a quick spread-out subset first.
- Needs the precomputed archive `outputs/hil_fullset/hil_fullset.npz` (gitignored, ~200 MB). Build it once with
  `.venv/bin/python scripts/hardware/hil_fullset.py prepare` (needs `data_cache/`; about 1 h on 3-4 cores).
- No board: `hil_fullset.py run --selftest` (fake PS+PL; recomputes golden from the received bytes for the first 3
  trials, exact-window lookup for the rest).
- **Epoch window.** The bitstream keeps 1,000 samples before the trigger. ds005286 and ds005291 have their stimulus at
  1.1 s of a 3.0 s epoch, so their last 100 window samples are padded (last sample held). Expected outputs are
  golden on exactly what is streamed, so bit-exactness is checked on every trial; the summary reports both the
  board-window accuracy and the native-epoch accuracy (= `evaluate_golden.py`'s 0.4384).

### Live-paced demo (Phase 4, option 3)
```
.venv/bin/python scripts/hardware/hil_live.py --port /dev/ttyUSB1 --trials 10
```
Streams held-out trials at the real 1 kHz rate (absolute 1 ms schedule, 10-sample bursts) and shows the live state:
STREAMING (progress bar with the stimulus marker), WAITING, then RESULT with the board's class, the true rating
class, the golden check and a running tally; ends with the measured pacing and a confusion matrix. `--seed` picks a
different set of trials; `--source sim` uses the 10 committed vectors instead of the archive (true class shown as
`?`). No board: `--selftest` (measured 999.6 samples/s mean over 3 trials on 2026-11-19).

## If it does not work
- No `PAIN` reply: wrong port, PS app not running, or baud (default 921600; try `--baud 115200` and rebuild the app
  with `-DBAUD=115200`).
- ID register mismatch: bitstream not loaded, or address changed (check the address editor output in `build/bd.out`).
- Switch-over to Route F after 1.5 days of effort (see PLAN.md).

## Route F: PL-only demo (no PS, no PC, no software toolchain)
`release/pain_demo.bit` (rebuild: `vivado -mode batch -source vivado/build_demo.tcl`, about 4 min; sources `RTL/pain_demo_top.v`,
`vivado/zybo_demo.xdc`, ROMs `RTL/mem/demo_samples.mem` / `demo_expect.mem` from `scripts/hardware/gen_demo_rom.py`).
Three committed epochs (0 = High, 1 = Moderate, 3 = Low) sit in BRAM and are replayed through the real core.

Program it with Vivado Hardware Manager (Open Target -> Auto Connect -> Program Device -> `release/pain_demo.bit`), or
`xsdb`: `connect; fpga -file release/pain_demo.bit`. Boot-mode jumper (JP5) on JTAG.

| Control | Function |
|---|---|
| `sw[1:0]` | epoch: 0 = High, 1 = Moderate, 2 = Low |
| `sw[3]` | 0 = replay as fast as the core accepts samples (about 50 ms); 1 = real-time pace, 1 kHz (about 3 s + 46 ms) |
| `btn[0]` | start (press again after a result to run another) |
| `btn[1]` | reset |
| `led[0..2]` | Low / Moderate / High, one-hot, valid when the run is finished |
| `led[3]` | blinks while running; afterwards lit = class + 3 logits + 16 codes all equal the golden model, dark = mismatch |

Simulation (`bash sim/run_demo_sim.sh`, Icarus, ~1 min): sw=0, 1, 2 give the right class LED and match LED lit; sw=9 (paced mode,
divider shortened in the testbench) passes; a deliberately corrupted expectation ROM leaves the class LED right and the match LED dark.
Resources: 5,532 LUT, 5,137 FF, 46.5 BRAM36 (the sample ROM is about 24), WNS +7.007 ns at 50 MHz, 0.232 W, DRC clean (`reports/demo/`).
Not tested on hardware: MMCM lock, pin mapping, button feel. The 125 MHz sysclk (K17) is confirmed from the Digilent board files.

## Live preprocessing on the ARM (Phase 4, live path): NOT yet run on the board
Product view: amplifier → **ARM** (preprocessing) → PL classifier. In the lab the laptop only forwards the amplifier's
raw frames (every channel, int24 at 2⁻⁵ µV, 1 kHz), standing in for the front-end chip. The PS app (`ps_app/main.c` +
`ps_app/arm_chain.c`) does:
1. average reference (exact integer form `N·x − Σx`, only for Cz/C3/C4);
2. 0.078 Hz DC removal;
3. ±4 mV clamp and 50 Hz notch;
4. conversion to the PL's 20-bit / 2⁻¹⁰ µV samples;
5. the ±100 µV trial-reject flag.

Results are queued on the ARM, so none are lost while streaming continues. The UART switches to 4 Mbaud at run time
(64 channels need about 194 kB/s); the old `hil_host.py` / `hil_live.py` commands are unchanged.

Board-day steps (rebuild and reload the PS app first: `make -C ps_app`, then `bash scripts/hardware/load_board.sh
ps_app/pain_ps.elf`):
```
.venv/bin/python scripts/live/arm_stream.py --port /dev/ttyUSB1 --subject ds005284/sub-001            # verify, link speed
.venv/bin/python scripts/live/arm_stream.py --port /dev/ttyUSB1 --subject ds005284/sub-001 --paced    # real-time 1 kHz demo
```
Pass = every result bit-exact with the golden model on the Python chain's output, the ARM's sample hash equal to Python's
(checks every sample, not just the results), matching reject flags, and 0 UART overruns. Needs the continuous recording
in `data_cache/continuous/` (`.venv/bin/python scripts/live/arm_chain.py download`).

Checked without the board (2026-11-20):
- `arm_chain.c` compiled natively equals the Python reference bit for bit on whole recordings (`arm_chain.py ctest`).
- `arm_stream.py --selftest` passes: protocol, 4 Mbaud switch, result queue, reject flags, hash.
- `arm_chain.c` equals the Python reference on all 24 locatable raw recordings (~46 M frames).
- Accuracy offline, same trials (`RESULTS.md` "Live preprocessing on the ARM"): ARM chain on raw recordings is within
  -2.8 to +1.7 points of the lab-processed epochs (85-87% same class).
- (superseded by the board results below)
- `arm_stream.py` locates trials from the data (`match_triggers`); pick subjects whose trials were located
  (`outputs/arm_chain/arm_chain_eval.json`, `located_per_subject`), e.g. ds005473/sub-011 (129/130) or
  ds005284/sub-015 (16/16).

On the board (2026-11-20), all PASS (`reports/board/arm_stream_*`):

| run | frames | results bit-exact | ARM hash | overruns | rate |
|---|---|---|---|---|---|
| ds005284/sub-015, link speed | 209,915 (64 ch) | 16/16 | match | 0 | 2,012 frames/s |
| ds005284/sub-015, `--paced` | 209,915 | 16/16 | match | 0 | 1,000.0 frames/s; results seen <= 47-74 ms after window end |
| ds005473/sub-011, link speed | 1,776,781 (63 ch) | 129/129 (2 rejects matched) | match | 0 | 2,078 frames/s |

The ARM keeps up with the 4 Mbaud link (about 2x real time), so ARM compute is not the limit. The old epoch-replay
path still passes on this build (`reports/board/hil_host_10epochs_armapp.log`, 10/10, 46.1 ms).

Bring-up problems met and fixed:
- `ps7_init` failed with "Cannot halt processor core" on a board left running by another session:
  `load_board.sh` now does `rst -system` first.
- The app never answered: the core kept halting at PC 0x14/0x1C ("Hardware Breakpoint") in the BSS-clear loop.
  hw_server arms the reset vector catch (DBGVCR bit 0, re-armed on every connection), and the loop shared a fetch
  block with the reset vector. `startup.S` now branches to 0x40 first, so nothing runs in the vector area.
- The PS app keeps the last baud rate (4 Mbaud after a run); `arm_stream.py` tries 921600 then `--baud`. A ping at
  the wrong rate is counted as junk by the ARM, so the overrun/junk check uses deltas from the start of the run
  (the first paced run, `..._paced_run1_junkcount.*`, was flagged FAIL for exactly this: 4 junk bytes, 16/16
  bit-exact, hash match, 0 overruns).
- The PL `LATENCY` register counts from the most recent pushed sample, so while streaming continuously it reads
  near 0 and is not a processing time; paced runs report host-side "result seen after window end" instead.
