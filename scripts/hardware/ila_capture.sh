#!/usr/bin/env bash
# Program the ILA build, then take both ILA captures while hil_host.py streams committed epochs.
#     source /tools/Xilinx/Vivado/2024.2/settings64.sh && bash scripts/hardware/ila_capture.sh [port] [z7|zybo]
# zybo = original Digilent Zybo (50 MHz PS clock): its own bitstream and PS init.
set -e
cd "$(dirname "$0")/../.."
PORT=${1:-/dev/ttyUSB1}
TAG=${2:-z7}
PS7=release/ps7_init.tcl; ELF=release/pain_ps.elf
[ "$TAG" = zybo ] && { PS7=release/ps7_init_zybo.tcl; ELF=release/pain_ps_zybo.elf; }
OUT=outputs/ila
mkdir -p $OUT
BIT=release/pain_${TAG}_ila.bit PS7=$PS7 bash scripts/hardware/load_board.sh $ELF
sleep 2
for mode in classify timeline; do
    rm -f $OUT/armed_$mode
    vivado -mode batch -nojournal -log $OUT/ila_$mode.log -source scripts/hardware/ila_capture.tcl -tclargs $mode $OUT $TAG &
    VPID=$!
    while [ ! -f $OUT/armed_$mode ]; do sleep 1; kill -0 $VPID 2>/dev/null || { echo "vivado exited"; exit 1; }; done
    .venv/bin/python scripts/hardware/hil_host.py --port $PORT --epochs 0 1 2 | tee $OUT/hil_$mode.log
    wait $VPID
    rm -f $OUT/armed_$mode
done
echo "ILA captures in $OUT"
