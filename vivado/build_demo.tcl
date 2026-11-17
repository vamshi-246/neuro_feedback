# Route F (PL-only demo) -> bitstream. From the repo root:
#     source /tools/Xilinx/Vivado/2024.2/settings64.sh
#     vivado -mode batch -source vivado/build_demo.tcl
# Output: release/pain_demo.bit, reports/demo/*.rpt
set root [file normalize [file join [file dirname [info script]] ..]]
cd [file join $root RTL]      ;# $readmemh paths are relative to RTL/ (absolute paths with spaces break -generic)
set rep [file join $root reports demo]
file mkdir $rep
read_verilog [list sdp_ram.v rom_sync.v mul_seq.v isqrt_seq.v filtfilt_engine.v feature_engine.v \
    threshold_quantizer.v linear_classifier.v pain_classifier_top.v pain_demo_top.v]
read_xdc [list [file join $root vivado zybo_demo.xdc]]
synth_design -top pain_demo_top -part xc7z010clg400-1 \
    -generic COEF_FILE=\"mem/coef.mem\" -generic TH_FILE=\"mem/thresh.mem\" \
    -generic W_FILE=\"mem/weights.mem\" -generic B_FILE=\"mem/bias.mem\"
opt_design
place_design
route_design
report_utilization -file [file join $rep utilization.rpt]
report_timing_summary -file [file join $rep timing.rpt]
report_power -file [file join $rep power.rpt]
report_drc -file [file join $rep drc.rpt]
write_bitstream -force [file join $root release pain_demo.bit]
puts "DEMO BUILD DONE"
