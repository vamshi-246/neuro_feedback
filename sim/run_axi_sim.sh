#!/usr/bin/env bash
# AXI-Lite wrapper simulation (Icarus). From the repo root:  bash sim/run_axi_sim.sh [E0 [NEP]]
set -e
cd "$(dirname "$0")"
cp ../RTL/mem/*.mem .
iverilog -g2005 -o tb_axi.vvp ../Testbench/tb_pain_axi.v ../RTL/*.v
vvp -n tb_axi.vvp +E0=${1:-0} +NEP=${2:-2}
