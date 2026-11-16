# Non-project Vivado synthesis of the no-MVAR pain classifier.
# Run from the RTL/ directory:
#     vivado -mode batch -source synth_vivado.tcl
# Default part is the one in the existing Vivado project (Zynq-7010). Override with
#     vivado -mode batch -source synth_vivado.tcl -tclargs <part>
# Optional second argument: clock period in ns (default 20 = 50 MHz; 40 = 25 MHz).
set part xc7z010clg400-1
set period 20.000
if {[llength $argv] > 0} { set part [lindex $argv 0] }
if {[llength $argv] > 1} { set period [lindex $argv 1] }

set here [file dirname [file normalize [info script]]]
cd $here

read_verilog [list \
    sdp_ram.v rom_sync.v mul_seq.v isqrt_seq.v \
    filtfilt_engine.v feature_engine.v threshold_quantizer.v linear_classifier.v \
    pain_classifier_top.v]
# Out-of-context: the core has ~250 I/O bits, more than the package pins; it is
# integrated behind an AXI wrapper on the board, so implement it without I/O buffers.
set outdir $here/../reports
file mkdir $outdir
set fh [open [file join $outdir clock.xdc] w]
puts $fh "create_clock -name clk -period $period \[get_ports clk\]"
close $fh
read_xdc [list $outdir/clock.xdc]

# ROM contents: paths relative to RTL/ (cwd, set above). Absolute paths break when the
# checkout path contains spaces, because -generic cannot carry a quoted value with spaces.
synth_design -top pain_classifier_top -part $part -mode out_of_context \
    -generic COEF_FILE=\"mem/coef.mem\" -generic TH_FILE=\"mem/thresh.mem\" \
    -generic W_FILE=\"mem/weights.mem\" -generic B_FILE=\"mem/bias.mem\"

report_utilization -file [file join $outdir utilization_synth.rpt]
report_timing_summary -file [file join $outdir timing_synth.rpt]
opt_design
place_design
route_design
report_utilization -file [file join $outdir utilization_impl.rpt]
report_timing_summary -file [file join $outdir timing_impl.rpt]
report_power -file [file join $outdir power.rpt]
report_drc -file [file join $outdir drc.rpt]
puts "done: see $outdir"
