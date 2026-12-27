source [file join [file dirname [info script]] qflow.tcl]

#NP list from the command line, default 1 2 4 8 16
set nps [expr {[llength $argv] > 0 ? $argv : {1 2 4 8 16}}]
set csv [open dse_results.csv w]
puts $csv "np,ok,alm,regs,dsp,bits,fmax_mhz,setup_slack_ns,cls_alm,cls_regs,cls_dsp"
close $csv
foreach np $nps {
  puts "NP = $np "
  set r [compile_design defect_top 640 480 10.0 $np dse_np$np]
  set csv [open dse_results.csv a]
  set row [list $np [dict get $r ok]]
  foreach k {alm regs dsp bits fmax slack cls_alm cls_regs cls_dsp} {
    set v [expr {[dict exists $r $k] ? [dict get $r $k] : "?"}]
    lappend row "\"$v\""
  }
  puts $csv [join $row ","]
  close $csv
  puts "NP = $np: [join $row {, }]"
}
puts "Done: dse_results.csv"
