#!/usr/bin/env bash
# Route F demo simulation (Icarus). From the repo root:  bash sim/run_demo_sim.sh
# Runs sw=0,1,2 (High, Moderate, Low), sw=9 (paced mode, epoch 1) plus a negative test with a corrupted expectation (match LED must stay dark).
set -e
cd "$(dirname "$0")"
cp ../RTL/mem/*.mem .
python3 - <<'P'
L = open('../RTL/mem/demo_expect.mem').read().split()
open('demo_expect_bad.mem', 'w').write("\n".join(f"{int(x, 16) ^ 1:064x}" for x in L) + "\n")
P
iverilog -g2005 -DSIM -o tb_demo.vvp ../Testbench/tb_pain_demo.v ../RTL/pain_demo_top.v ../RTL/pain_classifier_top.v \
    ../RTL/sdp_ram.v ../RTL/rom_sync.v ../RTL/mul_seq.v ../RTL/isqrt_seq.v ../RTL/filtfilt_engine.v \
    ../RTL/feature_engine.v ../RTL/threshold_quantizer.v ../RTL/linear_classifier.v
iverilog -g2005 -DSIM -Ptb_pain_demo.EXPF=\"demo_expect_bad.mem\" -Ptb_pain_demo.EXPECT_MATCH=0 -o tb_demo_bad.vvp \
    ../Testbench/tb_pain_demo.v ../RTL/pain_demo_top.v ../RTL/pain_classifier_top.v ../RTL/sdp_ram.v ../RTL/rom_sync.v \
    ../RTL/mul_seq.v ../RTL/isqrt_seq.v ../RTL/filtfilt_engine.v ../RTL/feature_engine.v ../RTL/threshold_quantizer.v \
    ../RTL/linear_classifier.v
for s in 0 1 2 9; do vvp -n tb_demo.vvp +SW=$s > demo_sw$s.log 2>&1 & done
vvp -n tb_demo_bad.vvp +SW=0 > demo_bad.log 2>&1 &
wait
grep -h "sw=\|PASS\|FAIL" demo_sw*.log demo_bad.log
