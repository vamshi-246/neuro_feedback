#!/usr/bin/env bash
# Post-synthesis / post-implementation functional simulation with Vivado xsim.
#     bash sim/run_netlist_sim.sh synth|impl [nepochs]
# Needs Vivado (source /tools/Xilinx/Vivado/2024.2/settings64.sh) and netlists from
# `cd RTL && vivado -mode batch -source gen_netlists.tcl`. Epochs run as parallel processes.
set -e
cd "$(dirname "$0")"
kind=${1:-synth}; nep=${2:-10}
net=netlist/post_$kind.v
work=netlist/work_$kind; rm -rf $work; mkdir -p $work; cp ../RTL/mem/*.mem *.mem $work/ 2>/dev/null || true
cd $work
xvlog ../../../Testbench/tb_netlist_top.v ../../../sim/$net -L unisims_ver >/dev/null 2>&1 || xvlog ../../../Testbench/tb_netlist_top.v ../../../sim/$net
xvlog $XILINX_VIVADO/data/verilog/src/glbl.v >/dev/null
xelab -L unisims_ver -debug off tb_pain_classifier_top glbl -s snap >/dev/null
for ((e = 0; e < nep; e++)); do
    mkdir -p ep$e; (cd ep$e; cp ../*.mem .; cp -r ../xsim.dir xsim.dir; xsim snap -runall -testplusarg E0=$e -testplusarg NEP=1 > ../top_ep$e.log 2>&1) &
done
wait
grep -h "epoch\|PASS\|FAIL" top_ep*.log
