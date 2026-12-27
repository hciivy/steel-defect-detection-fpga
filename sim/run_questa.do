onbreak {resume}
if {[file exists work]} {vdel -all}
vlib work
vlog -sv ../rtl/mlp_q_pkg.sv ../rtl/hw16q_feat.sv ../rtl/hw16q_pack.sv ../rtl/classifier_seq.sv ../rtl/defect_top.sv ../rtl/defect_avmm.sv
vlog -sv ../tb/tb_classifier_seq.sv ../tb/tb_hw16q_cls.sv ../tb/tb_defect_top.sv ../tb/tb_defect_avmm.sv
foreach tb {tb_classifier_seq tb_hw16q_cls tb_defect_top tb_defect_avmm} {
  vsim -c -onfinish stop work.$tb
  run -all
  quit -sim
}
quit -f
