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
