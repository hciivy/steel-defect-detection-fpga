# Results

## Accuracy

Deployed model: seed 0, tested on 360 images (5760 blocks) that were not used for training. The outputs are those of the RTL.

| Metric | Value |
|---|---|
| Pass 1 precision / recall / F1 | 0.890 / 0.791 / 0.837 |
| Pass 2 accuracy on truly defective blocks | 0.963 |
| End-to-end accuracy, 6 defect classes and no defect | 0.792 |

| Class | Blocks | Pass 1 recall | Pass 2 recall | End-to-end recall |
|---|---|---|---|---|
| crazing | 689 | 0.730 | 0.984 | 0.720 |
| inclusion | 518 | 0.614 | 0.929 | 0.575 |
| patches | 653 | 0.916 | 0.965 | 0.885 |
| pitted_surface | 870 | 0.924 | 0.947 | 0.903 |
| rolled-in_scale | 522 | 0.628 | 0.998 | 0.626 |
| scratches | 421 | 0.838 | 0.960 | 0.829 |
| no defect | 2087 | 0.828 | | 0.828 |

Pass 2 recall counts only truly defective blocks and ignores Pass 1 errors.

These figures are per 50×50 block. They cannot be compared directly with whole-image classification accuracy or detection mAP on the same dataset.

## Model choice

Mean end-to-end accuracy over 5 train and test splits:

| Model | Features | Accuracy |
|---|---|---|
| Random forest, 300 trees | float | 0.798 |
| Ridge, 1 pass | float | 0.571 |
| Ridge, 2 passes | float with log2 | 0.708 |
| MLP with 16 hidden neurons, 2 passes | float with log2 | 0.786 |
| Same MLP | integer | 0.794 |
| Same MLP, 8-bit weights and activations | integer | 0.792 |
| Same MLP, 4-bit weights, 8-bit activations | integer | 0.753 |

## Area and timing

Quartus Prime Lite 25.1std, Cyclone V 5CSXFC6D6F31C6, slowest corner (Slow 1100 mV 85 °C).

| Design | ALMs | Registers | DSPs | Block RAM bits | Fmax |
|---|---|---|---|---|---|
| Fixed 200×200 core | 1,320 | 1,305 | 9 | 0 | 109.53 MHz |
| `defect_avmm`, up to 640×480 | 1,803 | 1,909 | 7 | 2,492,928 | 104.58 MHz |
| Complete DE10-Standard system | 2,141 | 2,490 | 7 | 2,493,440 | 76.84 MHz |

The board system runs at 50 MHz. `task9_eval.py` prints the area and power of the fixed 200×200 core, the only version with a power estimate: 22.5 mW core dynamic and 442.3 mW for the whole chip at 100 MHz, vectorless.

## Throughput at 100 MHz

| Image | Blocks | Time | Images per second |
|---|---|---|---|
| 200×200 | 16 | 4.81 ms | 208 |
| 520×310 | 77 | 23.1 ms | 43 |
| 640×480 | 130 | 39.0 ms | 26 |

These times start with the image already in the on-chip RAM.

## Sheet-level decision

Each defective block adds its severity times a position weight. The sheet is rejected when the total reaches 28. A false accept is assumed to cost 3 times a false reject. Thresholds were tuned on 180 images and tested on another 180.

| Configuration | Cost | False accepts | False rejects |
|---|---|---|---|
| Default threshold, t1 = 1 | 91 | 29 | 4 |
| Tuned threshold, t1 = -1495 | 52 | 7 | 31 |
| Reject everything | 85 | 0 | 85 |
| Accept everything | 285 | 95 | 0 |

Tuning one register lowers the cost by 43%. Severities, weights and costs are design assumptions, not plant data.

## Sample results

![Sample results](images/demo_samples.png)

Each row shows the input image, the result at t1 = 1 and the result at t1 = -1495. Black and white dashed boxes are ground truth, red dashed blocks are missed defects.

## Board check

Six test images, one per class, were run on the DE10-Standard at both thresholds and compared pixel by pixel with the simulated board. All 12 result images matched, and so did the cycle counts.

| Image | t1 = 1 | t1 = -1495 |
|---|---|---|
| crazing_10 | ACCEPT, 13/16 blocks | ACCEPT, 16/16 |
| inclusion_102 | ACCEPT, 4/16 | REJECT, 9/16 |
| patches_102 | ACCEPT, 7/16 | REJECT, 12/16 |
| pitted_surface_100 | REJECT, 14/16 | REJECT, 16/16 |
| rolled-in_scale_10 | ACCEPT, 5/16 | REJECT, 10/16 |
| scratches_102 | ACCEPT, 5/16 | ACCEPT, 7/16 |
