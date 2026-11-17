# Writes functional-simulation netlists of pain_classifier_top for post-synthesis and
# post-implementation simulation (xsim). Hierarchy is preserved so the testbench can still
# probe u_fe. Not used for the reported numbers (those come from synth_vivado.tcl).
#     cd RTL && vivado -mode batch -source gen_netlists.tcl
set here [file dirname [file normalize [info script]]]
cd $here
set out [file normalize $here/../sim/netlist]
file mkdir $out
read_verilog [list sdp_ram.v rom_sync.v mul_seq.v isqrt_seq.v filtfilt_engine.v feature_engine.v \
    threshold_quantizer.v linear_classifier.v pain_classifier_top.v]
set fh [open [file join $out clock.xdc] w]
puts $fh "create_clock -name clk -period 20.000 \[get_ports clk\]"
close $fh
read_xdc [list [file join $out clock.xdc]]
synth_design -top pain_classifier_top -part xc7z010clg400-1 -mode out_of_context -flatten_hierarchy none \
    -generic COEF_FILE=\"mem/coef.mem\" -generic TH_FILE=\"mem/thresh.mem\" \
    -generic W_FILE=\"mem/weights.mem\" -generic B_FILE=\"mem/bias.mem\"
write_verilog -force -mode funcsim [file join $out post_synth.v]
opt_design
place_design
route_design
report_timing_summary -file [file join $out timing_hier.rpt]
write_verilog -force -mode funcsim [file join $out post_impl.v]
write_sdf -force [file join $out post_impl.sdf]
puts "netlists done"
