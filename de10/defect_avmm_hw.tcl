package require -exact qsys 16.0

set_module_property NAME defect_avmm
set_module_property VERSION 1.0
set_module_property DISPLAY_NAME "Steel surface defect detector (defect_avmm)"
set_module_property GROUP "Accelerators"
set_module_property EDITABLE false

add_fileset QUARTUS_SYNTH QUARTUS_SYNTH "" ""
set_fileset_property QUARTUS_SYNTH TOP_LEVEL defect_avmm
add_fileset_file mlp_q_pkg.sv      SYSTEM_VERILOG PATH ../rtl/mlp_q_pkg.sv
add_fileset_file hw16q_feat.sv     SYSTEM_VERILOG PATH ../rtl/hw16q_feat.sv
add_fileset_file hw16q_pack.sv     SYSTEM_VERILOG PATH ../rtl/hw16q_pack.sv
add_fileset_file classifier_seq.sv SYSTEM_VERILOG PATH ../rtl/classifier_seq.sv
add_fileset_file defect_top.sv     SYSTEM_VERILOG PATH ../rtl/defect_top.sv
add_fileset_file defect_avmm.sv    SYSTEM_VERILOG PATH ../rtl/defect_avmm.sv TOP_LEVEL_FILE

#folder with p1_*.mem and p2_*.mem
add_parameter MEM_DIR STRING "../mem/"
set_parameter_property MEM_DIR HDL_PARAMETER true
add_parameter MAX_W INTEGER 640
set_parameter_property MAX_W HDL_PARAMETER true
add_parameter MAX_H INTEGER 480
set_parameter_property MAX_H HDL_PARAMETER true
add_parameter NP INTEGER 1
set_parameter_property NP HDL_PARAMETER true

add_interface clock clock end
add_interface_port clock clk clk Input 1

add_interface reset reset end
set_interface_property reset associatedClock clock
set_interface_property reset synchronousEdges DEASSERT
add_interface_port reset rst_n reset_n Input 1

#pipelined reads, readdatavalid after 2 cycles
add_interface s0 avalon end
set_interface_property s0 associatedClock clock
set_interface_property s0 associatedReset reset
set_interface_property s0 addressUnits WORDS
set_interface_property s0 bitsPerSymbol 8
set_interface_property s0 readLatency 0
set_interface_property s0 maximumPendingReadTransactions 2
add_interface_port s0 avs_address       address       Input  18
add_interface_port s0 avs_write         write         Input  1
add_interface_port s0 avs_writedata     writedata     Input  32
add_interface_port s0 avs_byteenable    byteenable    Input  4
add_interface_port s0 avs_read          read          Input  1
add_interface_port s0 avs_readdata      readdata      Output 32
add_interface_port s0 avs_readdatavalid readdatavalid Output 1

add_interface irq interrupt end
set_interface_property irq associatedAddressablePoint s0
set_interface_property irq associatedClock clock
set_interface_property irq associatedReset reset
add_interface_port irq irq irq Output 1
