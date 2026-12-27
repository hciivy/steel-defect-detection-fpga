load_package flow

set RTL_FILES {../rtl/mlp_q_pkg.sv ../rtl/hw16q_feat.sv ../rtl/hw16q_pack.sv ../rtl/classifier_seq.sv ../rtl/defect_top.sv ../rtl/defect_avmm.sv}

proc read_file_lines {path} {
  if {![file exists $path]} { return {} }
  set fh [open $path]; set l [split [read $fh] "\n"]; close $fh
  return $l
}

#Fmax and setup slack at the Slow 1100mV 85C corner
proc parse_timing {rpt} {
  set fmax "?"; set slack "?"; set sect ""
  foreach ln [read_file_lines $rpt] {
    if {[regexp {;\s*(Slow 1100mV 85C Model Fmax Summary)\s*;} $ln]} { set sect fmax; continue }
    if {[regexp {;\s*(Slow 1100mV 85C Model Setup Summary)\s*;} $ln]} { set sect setup; continue }
    if {$sect eq "fmax" && [regexp {;\s*([0-9.]+) MHz\s*;\s*([0-9.]+) MHz\s*;\s*clk} $ln -> f1 f2]} {
      set fmax $f2; set sect ""
    }
    if {$sect eq "setup" && [regexp {;\s*clk\s*;\s*(-?[0-9.]+)\s*;} $ln -> s]} {
      set slack $s; set sect ""
    }
  }
  return [list $fmax $slack]
}

#resources of one entity in .fit.rpt
proc parse_entity {rpt ent} {
  set cols {}; set res [dict create alm ? regs ? dsp ? bits ?]
  set in_tab 0
  foreach ln [read_file_lines $rpt] {
    if {[string match "*Fitter Resource Utilization by Entity*" $ln]} { set in_tab 1; set cols {}; continue }
    if {!$in_tab} continue
    if {[llength $cols] == 0 && [string match "*Compilation Hierarchy Node*" $ln]} {
      set cols {}
      foreach c [split $ln ";"] { lappend cols [string trim $c] }
      continue
    }
    if {[llength $cols] > 0 && [string match "*|$ent *" "$ln "]} {
      set vals {}
      foreach v [split $ln ";"] { lappend vals [string trim $v] }
      for {set i 0} {$i < [llength $cols]} {incr i} {
        set c [lindex $cols $i]; set v [lindex $vals $i]
        regexp {^([0-9.]+)} $v -> v
        if {[string match "ALMs needed*" $c]}               { dict set res alm $v }
        if {[string match "Dedicated Logic Registers*" $c]} { dict set res regs $v }
        if {[string match "DSP Blocks*" $c]}                { dict set res dsp $v }
        if {[string match "Block Memory Bits*" $c]}         { dict set res bits $v }
      }
      break
    }
  }
  return $res
}

proc fit_summary {rpt key} {
  foreach ln [read_file_lines $rpt] {
    if {[regexp "^\\s*;?\\s*$key\\s*\[:;\]\\s*(\[^;\]+)" $ln -> v]} { return [string trim $v] }
  }
  return "?"
}

proc compile_design {top max_w max_h clk_ns np proj} {
  global RTL_FILES
  project_new $proj -overwrite
  set_global_assignment -name FAMILY "Cyclone V"
  set_global_assignment -name DEVICE 5CSXFC6D6F31C6
  set_global_assignment -name TOP_LEVEL_ENTITY $top
  foreach f $RTL_FILES { set_global_assignment -name SYSTEMVERILOG_FILE $f }
  set_global_assignment -name SDC_FILE $proj.sdc
  set_global_assignment -name PROJECT_OUTPUT_DIRECTORY out_$proj
  set_parameter -name MAX_W $max_w
  set_parameter -name MAX_H $max_h
  set_parameter -name NP $np
  if {$top eq "defect_avmm"} {
    set pins {rst_n avs_* irq}
  } else {
    set pins {rst_n start busy done img_w* img_h* t1* n_blk* rd_addr* rd_data* res_*}
  }
  #virtual pins, so only the logic is measured
  foreach p $pins { set_instance_assignment -name VIRTUAL_PIN ON -to $p }
  set f [open $proj.sdc w]
  puts $f "create_clock -name clk -period $clk_ns \[get_ports clk\]"
  puts $f "derive_clock_uncertainty"
  close $f
  set ok 1
  if {[catch {execute_flow -compile} err]} { puts "Compile error in $proj: $err"; set ok 0 }
  project_close
  set r [dict create proj $proj top $top np $np ok $ok]
  if {!$ok} { return $r }
  set fit "out_$proj/$proj.fit.summary"
  dict set r alm  [fit_summary $fit "Logic utilization \\(in ALMs\\)"]
  dict set r regs [fit_summary $fit "Total registers"]
  dict set r dsp  [fit_summary $fit "Total DSP Blocks"]
  dict set r bits [fit_summary $fit "Total block memory bits"]
  lassign [parse_timing "out_$proj/$proj.sta.rpt"] fmax slack
  dict set r fmax $fmax
  dict set r slack $slack
  set e [parse_entity "out_$proj/$proj.fit.rpt" "classifier_seq:u_cls"]
  dict set r cls_alm  [dict get $e alm]
  dict set r cls_regs [dict get $e regs]
  dict set r cls_dsp  [dict get $e dsp]
  return $r
}
