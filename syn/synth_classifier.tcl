#Vivado, change the part with -tclargs
set part   [expr {[llength $argv] > 0 ? [lindex $argv 0] : "xc7z020clg400-1"}]
set CLK_NS 10.0

read_verilog -sv ../rtl/mlp_q_pkg.sv
read_verilog -sv ../rtl/classifier_seq.sv
synth_design -top classifier_seq -part $part -mode out_of_context

create_clock -name clk -period $CLK_NS [get_ports clk]

report_utilization    -file syn_util.rpt
report_timing_summary -file syn_timing.rpt -max_paths 5

set wns  [get_property SLACK [get_timing_paths -max_paths 1 -setup]]
set fmax [format "%.1f" [expr {1000.0 / ($CLK_NS - $wns)}]]
set f [open syn_summary.txt w]
puts $f "part      $part"
puts $f "clock     $CLK_NS ns"
puts $f "WNS       $wns ns"
puts $f "Fmax_est  $fmax MHz (post synthesis, before place and route)"
foreach t {LUT FD DSP48E1 RAMB18 RAMB36 CARRY4} {
  puts $f [format "%-9s %s" $t [llength [get_cells -hier -filter "REF_NAME =~ ${t}*"]]]
}
close $f
puts "syn_summary.txt "
puts [read [open syn_summary.txt]]
