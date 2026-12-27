#!/bin/bash
set -e
cd "$(dirname "$0")"
NP=${1:-1}
RTL="../rtl/mlp_q_pkg.sv ../rtl/hw16q_feat.sv ../rtl/hw16q_pack.sv ../rtl/classifier_seq.sv ../rtl/defect_top.sv ../rtl/defect_avmm.sv"
mkdir -p build
for tb in tb_classifier_seq tb_hw16q_cls tb_defect_top tb_defect_avmm; do
  opt="-GNP=$NP"
  if [ $tb = tb_defect_top ]; then opt=""; fi
  verilator --binary --timing -O3 -Wno-fatal -Wno-lint -Wno-style -Wno-MULTIDRIVEN \
    --top-module $tb $opt $RTL ../tb/$tb.sv -Mdir build/$tb > build/$tb.build.log 2>&1
  ./build/$tb/V$tb | tee build/$tb.log
  grep -q "^PASS" build/$tb.log
done
