#!/usr/bin/env bash
# Program the ILA build, then take both ILA captures while hil_host.py streams committed epochs.
#     source /tools/Xilinx/Vivado/2024.2/settings64.sh && bash scripts/hardware/ila_capture.sh [/dev/ttyUSB1]
set -e
cd "$(dirname "$0")/../.."
PORT=${1:-/dev/ttyUSB1}
OUT=outputs/ila
mkdir -p $OUT
BIT=release/pain_z7_ila.bit bash scripts/hardware/load_board.sh
sleep 2
for mode in classify timeline; do
    rm -f $OUT/armed_$mode
    vivado -mode batch -nojournal -log $OUT/ila_$mode.log -source scripts/hardware/ila_capture.tcl -tclargs $mode $OUT &
    VPID=$!
    while [ ! -f $OUT/armed_$mode ]; do sleep 1; kill -0 $VPID 2>/dev/null || { echo "vivado exited"; exit 1; }; done
    .venv/bin/python scripts/hardware/hil_host.py --port $PORT --epochs 0 1 2 | tee $OUT/hil_$mode.log
    wait $VPID
    rm -f $OUT/armed_$mode
done
echo "ILA captures in $OUT"
