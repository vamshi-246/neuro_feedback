# Board bring-up runbook (Zybo Z7-10, Route P)

Built and simulated without the board; **nothing below has run on hardware yet.**

Artifacts (committed in `release/`): `pain_z7.bit`, `pain_z7.xsa`, `ps7_init.tcl`.
Rebuild: `vivado -mode batch -source vivado/build_bd.tcl` (about 5 min; reports go to `reports/bd/`).
Design: Zynq PS7 (Digilent preset, FCLK0 = 50 MHz) -> AXI-Lite -> `pain_axi` at **0x40000000** (4 KB) -> `pain_classifier_top`.
LEDs: led0 = busy, led1 = result done, led3:2 = class (0 Low, 1 Moderate, 2 High).

## One-time PC setup
1. `getent group dialout` must list your user (log out and in after `usermod`). The Zybo shows two serial ports; the PS UART is
   usually `/dev/ttyUSB1` (check `dmesg` after plugging in).
2. Cable drivers: udev rules for Digilent/Xilinx USB are already installed. Replug the cable after any rule change.
3. PS app toolchain (not installed; the Vitis install has no ARM compiler): `sudo apt install gcc-arm-none-eabi make`, then
   `make -C ps_app`.
4. `python3 -c "import serial"` works already (pyserial 3.5).

## Run
```
source /tools/Xilinx/Vivado/2024.2/settings64.sh
bash scripts/hardware/load_board.sh                      # bitstream + PS init + PS app
python3 scripts/hardware/hil_host.py --port /dev/ttyUSB1  # 10 epochs, PASS/FAIL, latency from the on-chip counter
```
No board: `python3 scripts/hardware/hil_host.py --selftest` exercises the host logic against a fake PS (protocol,
packing, comparison only).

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
