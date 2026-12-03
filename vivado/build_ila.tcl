# Debug build: the Route-P system (PS7 + pain_axi) plus an Integrated Logic Analyzer (ILA) on the
# classifier's internal signals, for an on-chip waveform of the working prototype.
# RTL is unchanged; the ILA is added to the synthesized netlist (no source edits).
#     source /tools/Xilinx/Vivado/2024.2/settings64.sh
#     vivado -mode batch -source vivado/build_ila.tcl          (from the repo root)
# Optional: -tclargs zybo   for the original Digilent Zybo (50 MHz PS clock) instead of the Zybo Z7-10.
# Outputs: build/pain_<tag>_ila.bit, .ltx (probe file), build/ps7_init_<tag>.tcl, reports/ila/
set root [file normalize [file join [file dirname [info script]] ..]]
set board z7
if {[llength $argv] > 0} { set board [lindex $argv 0] }
set bpart [expr {$board eq "zybo" ? "digilentinc.com:zybo:part0:2.0" : "digilentinc.com:zybo-z7-10:part0:1.2"}]
set tag   [expr {$board eq "zybo" ? "zybo" : "z7"}]
set proj [file join $root build vivado_ila_$tag]
file delete -force $proj
set_param board.repoPaths [list [file join $env(HOME) .Xilinx Vivado 2024.2 data boards board_files]]
create_project pain_ila $proj -part xc7z010clg400-1
set_property board_part $bpart [current_project]
foreach f {sdp_ram rom_sync mul_seq isqrt_seq filtfilt_engine feature_engine threshold_quantizer
           linear_classifier pain_classifier_top pain_axi} {
    add_files [list [file join $root RTL $f.v]]
}
foreach m {coef thresh weights bias} { add_files [list [file join $root RTL mem $m.mem]] }
add_files -fileset constrs_1 [list [file join $root vivado zybo_leds.xdc]]
update_compile_order -fileset sources_1

create_bd_design design_1
set ps [create_bd_cell -type ip -vlnv xilinx.com:ip:processing_system7 processing_system7_0]
apply_bd_automation -rule xilinx.com:bd_rule:processing_system7 -config {make_external "FIXED_IO, DDR" apply_board_preset "1" Master "Disable" Slave "Disable"} $ps
set_property -dict [list CONFIG.PCW_USE_M_AXI_GP0 {1} CONFIG.PCW_FPGA0_PERIPHERAL_FREQMHZ 50] $ps
create_bd_cell -type module -reference pain_axi pain_axi_0
apply_bd_automation -rule xilinx.com:bd_rule:axi4 -config {Master "/processing_system7_0/M_AXI_GP0" Clk "Auto"} [get_bd_intf_pins pain_axi_0/s_axi]
set cc [create_bd_cell -type ip -vlnv xilinx.com:ip:xlconcat xlconcat_0]
set_property CONFIG.NUM_PORTS 3 $cc
create_bd_port -dir O -from 3 -to 0 led
connect_bd_net [get_bd_pins pain_axi_0/busy_o]  [get_bd_pins xlconcat_0/In0]
connect_bd_net [get_bd_pins pain_axi_0/done_o]  [get_bd_pins xlconcat_0/In1]
connect_bd_net [get_bd_pins pain_axi_0/class_o] [get_bd_pins xlconcat_0/In2]
connect_bd_net [get_bd_pins xlconcat_0/dout]    [get_bd_ports led]
assign_bd_address
validate_bd_design
save_bd_design
# global synthesis (not out-of-context) so the core's internal nets are visible to the ILA
set_property synth_checkpoint_mode None [get_files design_1.bd]
make_wrapper -files [get_files design_1.bd] -top
add_files -norecurse [list [file join $proj pain_ila.gen sources_1 bd design_1 hdl design_1_wrapper.v]]
set_property top design_1_wrapper [current_fileset]
update_compile_order -fileset sources_1
set_property STEPS.SYNTH_DESIGN.ARGS.FLATTEN_HIERARCHY none [get_runs synth_1]
launch_runs synth_1 -jobs 6
wait_on_run synth_1
set ps7 [lindex [glob -nocomplain [file join $proj pain_ila.gen sources_1 bd design_1 ip * ps7_init.tcl]] 0]
if {$ps7 ne ""} { file copy -force $ps7 [file join $root build ps7_init_$tag.tcl]; puts "PS7_INIT $ps7" }
# ---------------------------------------------------------------- ILA insertion (non-project, on the checkpoint)
close_project
open_checkpoint [file join $proj pain_ila.runs synth_1 design_1_wrapper.dcp]
read_xdc [list [file join $root vivado zybo_leds.xdc]]
# the PS7 IP constraints are not carried into this checkpoint: constrain FCLK0 (50 MHz) here
if {[llength [get_clocks -quiet -of_objects [get_pins -hier -filter {NAME =~ */PS7_i/FCLKCLK[0]}]]] == 0} {
    create_clock -name clk_fpga_0 -period 20.000 [get_pins -hier -filter {NAME =~ */PS7_i/FCLKCLK[0]}]
}
puts "CLOCKS: [get_clocks]"
set C "design_1_i/pain_axi_0/inst/u_core"
# nets driven by the Q pins of the named registers, in bit order
proc qnets {pat} {
    set cells [get_cells -quiet -hier -filter "NAME =~ $pat && PRIMITIVE_GROUP == FLOP_LATCH"]
    set out {}
    foreach c [lsort -dictionary $cells] { lappend out [get_nets -of [get_pins $c/Q]] }
    return $out
}
set probes [list \
    st_onehot    [qnets "$C/FSM_onehot_st_reg*"] \
    run          [qnets "$C/run_reg*"] \
    q_sel        [qnets "$C/u_fe/sel_reg*"] \
    ff_start     [qnets "$C/ff_start_reg"] \
    q_start      [qnets "$C/q_start_reg"] \
    lc_start     [qnets "$C/lc_start_reg"] \
    result_valid [qnets "$C/result_valid_reg"] \
    result_class [qnets "$C/result_class_reg*"] \
    lc_k         [qnets "$C/u_lc/k_reg*"] \
    lc_i         [qnets "$C/u_lc/i_reg*"] \
    lc_acc       [qnets "$C/u_lc/acc_reg*"] \
    logit_low    [qnets "$C/logit_low_reg*"] \
    logit_mod    [qnets "$C/logit_mod_reg*"] \
    logit_high   [qnets "$C/logit_high_reg*"] \
    s_valid      [qnets "design_1_i/pain_axi_0/inst/push_valid_reg"] \
    s_trigger    [qnets "design_1_i/pain_axi_0/inst/push_trig_reg"] \
    cycles       [qnets "design_1_i/pain_axi_0/inst/cycles_reg*"] ]
foreach {name nets} $probes { puts "PROBE $name: [llength $nets]" }
create_debug_core u_ila_0 ila
set_property C_DATA_DEPTH 2048 [get_debug_cores u_ila_0]
set_property C_TRIGIN_EN false [get_debug_cores u_ila_0]
set_property C_EN_STRG_QUAL true [get_debug_cores u_ila_0]
set_property C_INPUT_PIPE_STAGES 1 [get_debug_cores u_ila_0]
set_property ALL_PROBE_SAME_MU_CNT 2 [get_debug_cores u_ila_0]
set_property port_width 1 [get_debug_ports u_ila_0/clk]
connect_debug_port u_ila_0/clk [get_nets -of [get_pins design_1_i/processing_system7_0/FCLK_CLK0]]
set first 1
foreach {name nets} $probes {
    if {[llength $nets] == 0} { puts "SKIP $name"; continue }
    if {!$first} { create_debug_port u_ila_0 probe }
    set p [lindex [lsort -dictionary [get_debug_ports u_ila_0/probe*]] end]
    set_property port_width [llength $nets] $p
    connect_debug_port $p $nets
    puts "CONNECTED $name -> $p ([llength $nets])"
    set first 0
}
implement_debug_core
opt_design
place_design
route_design
set rep [file join $root reports ila_$tag]
file mkdir $rep
report_utilization -file [file join $rep utilization_ila.rpt]
report_timing_summary -file [file join $rep timing_ila.rpt]
report_debug_core -file [file join $rep debug_core.rpt]
file mkdir [file join $root build]
write_bitstream -force build/pain_${tag}_ila.bit
write_debug_probes -force build/pain_${tag}_ila.ltx
puts "ILA BUILD DONE"
