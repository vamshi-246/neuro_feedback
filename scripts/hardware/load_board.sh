#!/usr/bin/env bash
# Program the Zybo Z7-10: PL bitstream, PS init (clocks/MIO/DDR), then run the bare-metal PS app.
# Used on the board (2026-11-19/20). rst -system first: a board left halted by another debug
# session failed ps7_init ("Cannot halt processor core"). From the repo root:
#     source /tools/Xilinx/Vivado/2024.2/settings64.sh
#     bash scripts/hardware/load_board.sh [elf]
# The ELF defaults to ps_app/pain_ps.elf if built locally (make -C ps_app), else the committed
# release/pain_ps.elf (ARM-chain build, 2026-11-20, arm-none-eabi-gcc 13.2.1, verified on the board).
# Board: JP5 jumper on JTAG (or QSPI) boot mode is fine; power via the PROG UART/JTAG micro-USB.
set -e
cd "$(dirname "$0")/../.."
ELF=${1:-ps_app/pain_ps.elf}
[ -f "$ELF" ] || [ -n "$1" ] || ELF=release/pain_ps.elf
[ -f "$ELF" ] || { echo "missing $ELF (build it: make -C ps_app; needs gcc-arm-none-eabi)"; exit 1; }
BIT=${BIT:-release/pain_z7.bit}     # BIT=release/pain_z7_ila.bit for the ILA debug build
PS7=${PS7:-release/ps7_init.tcl}    # PS7=release/ps7_init_zybo.tcl for the original Zybo (50 MHz PS clock)
for f in "$PS7" "$BIT"; do
    [ -f "$f" ] || { echo "missing $f (rebuild: vivado -mode batch -source vivado/build_bd.tcl)"; exit 1; }
done
mkdir -p build
cat > build/load.tcl <<EOF
connect
targets -set -filter {name =~ "APU*"}
rst -system
after 1000
source $PS7
ps7_init
fpga -file $BIT
ps7_post_config
targets -set -nocase -filter {name =~ "ARM*#0"}
rst -processor
dow $ELF
con
puts "PS app running; use scripts/hardware/hil_host.py"
EOF
xsdb build/load.tcl
