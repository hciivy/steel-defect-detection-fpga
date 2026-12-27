load_package flow
project_new de10_demo -overwrite
set_global_assignment -name FAMILY "Cyclone V"
set_global_assignment -name DEVICE 5CSXFC6D6F31C6
set_global_assignment -name TOP_LEVEL_ENTITY de10_top
set_global_assignment -name SYSTEMVERILOG_FILE de10_top.sv
set_global_assignment -name QIP_FILE demo_sys/synthesis/demo_sys.qip
set_global_assignment -name SDC_FILE de10_top.sdc
set_global_assignment -name PROJECT_OUTPUT_DIRECTORY output_files
source pins.tcl
execute_flow -compile
project_close
puts "Done: output_files/de10_demo.sof"
