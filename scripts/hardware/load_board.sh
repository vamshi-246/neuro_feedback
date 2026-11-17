#!/usr/bin/env bash
# Program the Zybo Z7-10: PL bitstream, PS init (clocks/MIO/DDR), then run the bare-metal PS app.
# UNTESTED on hardware (written before the board was available). From the repo root:
#     source /tools/Xilinx/Vivado/2024.2/settings64.sh
#     bash scripts/hardware/load_board.sh [ps_app/pain_ps.elf]
# Board: JP5 jumper on JTAG (or QSPI) boot mode is fine; power via the PROG UART/JTAG micro-USB.
set -e
cd "$(dirname "$0")/../.."
ELF=${1:-ps_app/pain_ps.elf}
[ -f "$ELF" ] || { echo "missing $ELF (build it: make -C ps_app; needs gcc-arm-none-eabi)"; exit 1; }
cat > build/load.tcl <<EOF
connect
targets -set -filter {name =~ "APU*"}
source release/ps7_init.tcl
ps7_init
fpga -file release/pain_z7.bit
ps7_post_config
targets -set -nocase -filter {name =~ "ARM*#0"}
rst -processor
dow $ELF
con
puts "PS app running; use scripts/hardware/hil_host.py"
EOF
xsdb build/load.tcl
