#project name, default defect_top
set proj [expr {[llength $argv] > 0 ? [lindex $argv 0] : "defect_top"}]
project_open $proj
create_timing_netlist -model slow
read_sdc
update_timing_netlist
report_timing -setup -npaths 20 -detail summary -file worst_paths_$proj.txt
report_timing -setup -npaths 3 -detail path_only -file worst_paths_$proj.txt -append
delete_timing_netlist
project_close
