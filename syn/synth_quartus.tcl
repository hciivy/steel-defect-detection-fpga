source [file join [file dirname [info script]] qflow.tcl]

#arguments: TOP MAX_W MAX_H CLK_NS NP
set top    [expr {[llength $argv] > 0 ? [lindex $argv 0] : "defect_top"}]
set max_w  [expr {[llength $argv] > 1 ? [lindex $argv 1] : 640}]
set max_h  [expr {[llength $argv] > 2 ? [lindex $argv 2] : 480}]
set clk_ns [expr {[llength $argv] > 3 ? [lindex $argv 3] : 10.0}]
set np     [expr {[llength $argv] > 4 ? [lindex $argv 4] : 1}]

set r [compile_design $top $max_w $max_h $clk_ns $np $top]
if {![dict get $r ok]} { exit 1 }
set out [open qor_$top.txt w]
puts $out "top        $top (up to ${max_w}x${max_h}, NP = $np, constraint $clk_ns ns)"
foreach {k n} {alm "ALM" regs "Registers" dsp "DSP" bits "Block memory bits" fmax "Fmax Slow 85C (MHz)" slack "Setup slack Slow 85C (ns)" cls_alm "classifier_seq ALM" cls_regs "classifier_seq registers" cls_dsp "classifier_seq DSP"} {
  puts $out [format "%-28s %s" $n [dict get $r $k]]
}
close $out
set f [open qor_$top.txt]; puts [read $f]; close $f
