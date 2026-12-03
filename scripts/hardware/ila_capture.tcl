# Capture an ILA waveform from the running prototype (Vivado Hardware Manager, batch).
# The board must already run the ILA build: BIT=release/pain_z7_ila.bit bash scripts/hardware/load_board.sh
#     vivado -mode batch -source scripts/hardware/ila_capture.tcl -tclargs <classify|timeline> <outdir>
#   classify : trigger on result_valid; 2048 cycles at 50 MHz ending just after the result
#              (the 48 multiply-accumulates of the classifier, the logits and the class)
#   timeline : store only the stage-start pulses (trigger, 9 filter runs, quantizer, classifier, result)
#              with the on-chip cycle counter, so one stored sample = one stage of the 46 ms epoch
# While it waits, stream epochs from another shell: scripts/hardware/hil_host.py --port /dev/ttyUSB1
set mode [lindex $argv 0]
set out  [file normalize [lindex $argv 1]]
set tag  [expr {[llength $argv] > 2 ? [lindex $argv 2] : "z7"}]
file mkdir $out
set root [file normalize [file join [file dirname [info script]] .. ..]]
open_hw_manager
connect_hw_server -allow_non_jtag
open_hw_target
set dev [lindex [get_hw_devices xc7z010*] 0]
current_hw_device $dev
set_property PROBES.FILE [file join $root release pain_${tag}_ila.ltx] $dev
set_property FULL_PROBES.FILE [file join $root release pain_${tag}_ila.ltx] $dev
refresh_hw_device $dev
set ila [lindex [get_hw_ilas -of_objects $dev] 0]
puts "ILA: $ila  probes: [llength [get_hw_probes -of_objects $ila]]"
proc P {name} { return [get_hw_probes -of_objects [lindex [get_hw_ilas] 0] -filter "NAME =~ *$name*"] }
reset_hw_ila $ila
if {$mode eq "classify"} {
    set_property CONTROL.CAPTURE_MODE ALWAYS $ila
    set_property CONTROL.DATA_DEPTH 2048 $ila
    set_property CONTROL.TRIGGER_POSITION 1950 $ila
    set_property CONTROL.TRIGGER_CONDITION AND $ila
    set_property TRIGGER_COMPARE_VALUE eq1'b1 [P result_valid]
} else {
    set_property CONTROL.CAPTURE_MODE BASIC $ila
    set_property CONTROL.CAPTURE_CONDITION OR $ila
    foreach n {push_trig ff_start q_start lc_start result_valid} {
        set_property CAPTURE_COMPARE_VALUE eq1'b1 [P $n]
    }
    set_property CONTROL.DATA_DEPTH 16 $ila
    set_property CONTROL.TRIGGER_POSITION 0 $ila
    set_property TRIGGER_COMPARE_VALUE eq1'b1 [P push_trig]
}
run_hw_ila $ila
set f [open [file join $out armed_$mode] w]; close $f
puts "ARMED $mode: stream epochs now"
wait_on_hw_ila -timeout 10 $ila
set data [upload_hw_ila_data $ila]
write_hw_ila_data -force -csv_file [file join $out ila_$mode.csv] $data
write_hw_ila_data -force [file join $out ila_$mode.ila] $data
puts "CAPTURED $mode -> $out"
close_hw_target
