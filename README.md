# Steel Surface Defect Detection on FPGA

A SystemVerilog accelerator that finds and classifies defects on steel surface images. It splits an image into 50×50 blocks, computes 16 integer features per block and classifies each block with a two-pass 8-bit MLP. The RTL is bit-exact with a Python golden model and runs on a DE10-Standard board (Cyclone V).

![Demo results](docs/images/demo.png)

*Rolled-in scale: input image, default threshold (t1 = 1), cost-tuned threshold (t1 = -1495). Tuning turns a wrong ACCEPT into the correct REJECT. Black and white dashed boxes are ground truth. [More samples](docs/results.md#sample-results).*

## Highlights

| Item | Result |
|---|---|
| End-to-end block accuracy (7 classes, 5760 test blocks) | 0.792 |
| Pass 1 precision / recall | 0.890 / 0.791 |
| Pass 2 accuracy on truly defective blocks | 0.963 |
| Latency, 200×200 image | 480,797 cycles, 4.81 ms at 100 MHz |
| Area with image RAM and Avalon-MM interface | 1,803 ALMs (4.3%), 7 DSPs, 2.49 Mbit block RAM |
| Fmax, Slow 1100 mV 85 °C | 104.58 MHz |
| RTL against golden model | 100% match, intermediate values included |
| Real board against simulated board | 12 of 12 runs identical |

## How it works

```mermaid
flowchart LR
  IMG[Image RAM] --> F[hw16q_feat<br/>16 integer sums per block]
  F --> P[hw16q_pack<br/>log2 compression]
  P --> C1[Pass 1<br/>defect or not]
  C1 -- "o1 >= t1" --> C2[Pass 2<br/>6 defect types]
  C1 -- "o1 < t1" --> R[Result RAM]
  C2 --> R
  R --> SW[PC software<br/>ACCEPT / REJECT]
```

- Features are integer only: intensity sum, central moments of order 2 to 4, a 10-bin LBP histogram and two gradient sums. There is no divider.
- Pass 1 and Pass 2 share one MAC. Pass 2 runs only on blocks flagged by Pass 1, which removes 24.4% of the MAC operations.
- Image size (50×50 to 640×480) and the Pass 1 threshold are set at run time through registers.
- The accept or reject rule for a whole sheet stays in software, so costs can change without touching the hardware.

More detail: [architecture](docs/architecture.md), [register map](docs/register_map.md), [results](docs/results.md), [DE10-Standard demo](docs/de10_demo.md).

## Repository layout

```
rtl/        synthesizable SystemVerilog
tb/         four self-checking testbenches
sim/        Verilator and Questa run scripts
mem/        weights, biases and golden test vectors
syn/        Quartus and Vivado scripts, MAC lane exploration
de10/       Platform Designer system, pins, top level and prebuilt .sof
python/     labelling, training, quantization, export, evaluation, PC software
results/    synthesis reports
docs/       documentation
data/       how to get the dataset
```

## Quick start

Try the simulated board on the sample images. No FPGA or dataset is needed.

```
pip install -r requirements.txt
cd python
python defect_pc.py --board sim --img samples/images/inclusion_3.jpg --ann-dir samples/annotations --outline
```

The result is written to `python/demo_results/`. Use `--gui` to pick images in a window.

Run the RTL testbenches with Verilator 5.020 or later:

```
cd sim
./run_verilator.sh
```

With Questa:

```
cd sim
vsim -c -do run_questa.do
```

Synthesize with Quartus Prime (arguments are top, maximum width, maximum height, clock period in ns, MAC lanes):

```
cd syn
quartus_sh -t synth_quartus.tcl defect_avmm 640 480 10.0 1
quartus_sta -t report_paths.tcl defect_avmm
```

Keep the repository in a path without spaces or accented characters, since Quartus and Questa can fail on them.

## Verification

| Testbench | Device under test | Checks |
|---|---|---|
| `tb_classifier_seq` | `classifier_seq` | accumulator and activation of every hidden neuron, all logits, gating |
| `tb_hw16q_cls` | `hw16q_pack` and `classifier_seq` | the 16 input lanes, Pass 1 logit, final class |
| `tb_defect_top` | `defect_top` | 16 sums per block, class and block order at 200×200 and 520×310 |
| `tb_defect_avmm` | `defect_avmm` | the full software flow over Avalon-MM at two thresholds |

`tb_classifier_seq` and `tb_hw16q_cls` pass on all 5760 vectors with 1, 2, 4, 8 and 16 MAC lanes.

## Python flow

| Step | Script |
|---|---|
| Block labels | `neu_det_grid_pipeline.py`, `check_labels.py` |
| SVM and random forest baseline | `task3_baseline_svm_rf.py`, `diagnose_task3.py`, `ablation_features.py` |
| Ridge and MLP models | `task4_ridge_mlp.py`, `task4_summary.py` |
| Integer features | `task4b_hw_fixed_features.py` |
| Quantization and golden model | `task4c_quantize.py` |
| Weights and test vectors for RTL | `task4d_export_rtl.py`, `task4e_export_raw.py`, `task4f_export_img.py`, `task4g_export_any.py` |
| Sheet-level decision | `task8_economic.py` |
| Final evaluation | `task9_eval.py` |
| PC software and figures | `defect_pc.py`, `make_test_folder.py`, `make_demo_figure.py`, `fig31_grid.py` |

Run every script from the `python/` folder. `python/outputs/` already holds the extracted features and the golden model, so the steps from `task4_ridge_mlp.py` on can be repeated. Steps that read images need the dataset, see [data](data/README.md).

## Limitations

- Pass 1 causes 64% of the wrong blocks, mostly missed inclusion and rolled-in scale.
- Accuracy was measured on NEU-DET only, not on camera images.
- Power is a vectorless Quartus estimate, not a board measurement.
- The JTAG link takes about 1 s per image and is meant for demos only.

## Copyright

© 2026 Duong Chi Vy. All rights reserved. The sample images and annotations come from the NEU-DET dataset, see [data](data/README.md).
