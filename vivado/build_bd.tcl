# Zynq PS7 + pain_axi block design -> bitstream + XSA (Phase 2, Route P).
#     source /tools/Xilinx/Vivado/2024.2/settings64.sh
#     vivado -mode batch -source vivado/build_bd.tcl        (from the repo root)
# Optional: -tclargs <fclk_mhz>   (default 50)
set root  [file normalize [file join [file dirname [info script]] ..]]
set proj  [file join $root build vivado_pain]
set fclk  50
if {[llength $argv] > 0} { set fclk [lindex $argv 0] }
file delete -force $proj
# Digilent board files live in the per-user Vivado data dir (not found by default).
set_param board.repoPaths [list [file join $env(HOME) .Xilinx Vivado 2024.2 data boards board_files]]
create_project pain_z7 $proj -part xc7z010clg400-1
set_property board_part digilentinc.com:zybo-z7-10:part0:1.2 [current_project]

foreach f {sdp_ram rom_sync mul_seq isqrt_seq filtfilt_engine feature_engine threshold_quantizer
           linear_classifier pain_classifier_top pain_axi} {
    add_files [list [file join $root RTL $f.v]]
}
# ROM images are found by $readmemh by file name when added as project sources.
foreach m {coef thresh weights bias} { add_files [list [file join $root RTL mem $m.mem]] }
add_files -fileset constrs_1 [list [file join $root vivado zybo_leds.xdc]]
update_compile_order -fileset sources_1

create_bd_design design_1
set ps [create_bd_cell -type ip -vlnv xilinx.com:ip:processing_system7 processing_system7_0]
apply_bd_automation -rule xilinx.com:bd_rule:processing_system7 -config {make_external "FIXED_IO, DDR" apply_board_preset "1" Master "Disable" Slave "Disable"} $ps
set_property -dict [list CONFIG.PCW_USE_M_AXI_GP0 {1} CONFIG.PCW_FPGA0_PERIPHERAL_FREQMHZ $fclk] $ps

create_bd_cell -type module -reference pain_axi pain_axi_0
apply_bd_automation -rule xilinx.com:bd_rule:axi4 -config {Master "/processing_system7_0/M_AXI_GP0" Clk "Auto"} [get_bd_intf_pins pain_axi_0/s_axi]

# LEDs: busy, done, class[1:0]
set cc [create_bd_cell -type ip -vlnv xilinx.com:ip:xlconcat xlconcat_0]
set_property CONFIG.NUM_PORTS 3 $cc
set sl [create_bd_cell -type ip -vlnv xilinx.com:ip:xlslice xlslice_0]
create_bd_port -dir O -from 3 -to 0 led
connect_bd_net [get_bd_pins pain_axi_0/busy_o]  [get_bd_pins xlconcat_0/In0]
connect_bd_net [get_bd_pins pain_axi_0/done_o]  [get_bd_pins xlconcat_0/In1]
connect_bd_net [get_bd_pins pain_axi_0/class_o] [get_bd_pins xlconcat_0/In2]
connect_bd_net [get_bd_pins xlconcat_0/dout]    [get_bd_ports led]
delete_bd_objs $sl

assign_bd_address
puts [get_bd_addr_segs]
validate_bd_design
save_bd_design

make_wrapper -files [get_files design_1.bd] -top
add_files -norecurse [list [file join $proj pain_z7.gen sources_1 bd design_1 hdl design_1_wrapper.v]]
set_property top design_1_wrapper [current_fileset]
update_compile_order -fileset sources_1

set rep [file join $root reports bd]
file mkdir $rep
launch_runs synth_1 -jobs 6
wait_on_run synth_1
launch_runs impl_1 -to_step write_bitstream -jobs 6
wait_on_run impl_1
open_run impl_1
report_utilization -file [file join $rep utilization_bd.rpt]
report_timing_summary -file [file join $rep timing_bd.rpt]
report_power -file [file join $rep power_bd.rpt]
report_drc -file [file join $rep drc_bd.rpt]
file mkdir [file join $root build]
file copy -force [file join $proj pain_z7.runs impl_1 design_1_wrapper.bit] [file join $root build pain_z7.bit]
write_hw_platform -fixed -include_bit -force [file join $root build pain_z7.xsa]
puts "BUILD DONE"
