package require -exact qsys 16.0

create_system demo_sys
set_project_property DEVICE_FAMILY {Cyclone V}
set_project_property DEVICE {5CSXFC6D6F31C6}

#50 MHz clock
add_instance clk_0 clock_source
set_instance_parameter_value clk_0 clockFrequency 50000000
set_instance_parameter_value clk_0 clockFrequencyKnown true
set_instance_parameter_value clk_0 resetSynchronousEdges DEASSERT

add_instance jtag_master altera_jtag_avalon_master

add_instance dut defect_avmm
set_instance_parameter_value dut MEM_DIR "[file join [pwd] .. mem]/"
set_instance_parameter_value dut MAX_W 640
set_instance_parameter_value dut MAX_H 480
set_instance_parameter_value dut NP 1

add_connection clk_0.clk jtag_master.clk
add_connection clk_0.clk dut.clock
add_connection clk_0.clk_reset jtag_master.clk_reset
add_connection clk_0.clk_reset dut.reset
add_connection jtag_master.master dut.s0
set_connection_parameter_value jtag_master.master/dut.s0 baseAddress 0x00000000

add_interface clk clock sink
set_interface_property clk EXPORT_OF clk_0.clk_in
add_interface reset reset sink
set_interface_property reset EXPORT_OF clk_0.clk_in_reset

save_system demo_sys.qsys
