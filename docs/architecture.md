# Architecture

## Module hierarchy

```
defect_avmm          Avalon-MM agent: image RAM, registers, result RAM, interrupt
└── defect_top       core: image in, one result per block out
    ├── hw16q_feat       16 integer sums per block
    ├── hw16q_pack       log2 compression, combinational
    └── classifier_seq   two-pass MLP
```

## Block grid

Blocks are always 50×50, because the weights assume 2500 pixels. The grid has ceil(W / 50) columns and ceil(H / 50) rows. When the size is not a multiple of 50, the last block of a row or column is shifted back inside the image and overlaps its neighbor.

![Block grid](images/block_grid.png)

## Feature extraction: hw16q_feat

| Sum | Definition | Width |
|---|---|---|
| S1 | sum of x | 20 |
| A2, A3, A4 | sum of d², d³, d⁴ with d = x - mu | 26, 33 signed, 40 |
| GX, GY | sum of absolute horizontal and vertical differences inside the block | 20 |
| LBP0 to LBP9 | uniform LBP histogram, 8 neighbors on the whole image, edge pixels repeated | 12 each |

The mean is `mu = (S1 * 429497 + 2^29) >> 30`, which equals round(S1 / 2500) for every valid S1.

| State | Work |
|---|---|
| INIT | count blocks per axis by repeated subtraction |
| P1 | scan 1, one pixel per cycle, accumulate S1 |
| MU | compute the mean |
| P2_RD, P2_ACC | scan 2, 11 cycles per pixel: read the center and 8 neighbors, then accumulate |
| OUT | hold the 16 sums until the classifier takes them |

One block takes 30,003 cycles. Row and column addresses are updated by adders, so there is no multiplier on the image RAM address path.

## Log compression: hw16q_pack

`lod(v)` approximates log2 with a leading-one detector and 4 fraction bits: the position of the leading one, followed by the next 4 bits. `lod(0)` is 0. It is applied to A2, A3 (keeping its sign), A4, GX and GY. S1 and the LBP counts pass through unchanged.

## Classifier: classifier_seq

Each pass is an MLP with 16 inputs and 16 hidden neurons. Pass 1 has 1 output and Pass 2 has 6.

```
xc[i]   = x[i] - C[i]
acc1[j] = b1[j] + sum_i (xc[i] * W1[i][j]) << LSH[i]
h[j]    = min((max(acc1[j], 0) + 2^(SH-1)) >> SH, 255)
o[k]    = b2[k] + sum_j h[j] * W2[j][k]
```

Pass 1 flags a block when `o1 >= t1`. With t1 = 1 this is the same as `o1 > 0`. Pass 2 picks the largest of its 6 outputs, and a tie goes to the lowest index.

- The MAC has 3 pipeline stages: operand select, multiply and shift, accumulate.
- With one MAC lane, Pass 1 takes 326 cycles and Pass 2 takes 421 cycles.
- The parameter `NP` sets the number of parallel MAC lanes to 1, 2, 4, 8 or 16.

The classifier works on block k while the feature extractor scans block k + 1, so it is busy about 2% of the time. Going from 1 to 16 lanes costs 3.75 times the classifier area and shortens an image by 0.1%, which is why the design uses one lane.

![MAC lane exploration](images/dse_plot.png)

## Cycles per image

```
cycles = blocks * 30003 + 330 + 419 * g    (200x200 image)
```

`g` is 1 when the last block runs Pass 2. A 200×200 image takes 480,797 or 480,378 cycles, measured in simulation and on the board.

## Timing closure

| Step | Critical path | Fix | Fmax |
|---|---|---|---|
| 0 | first version of `defect_top` | | 48.12 MHz |
| 1 | argmax of six 48-bit logits in one cycle | running argmax | 74.81 MHz |
| 2 | subtract, square, square again, add in one cycle | registers after each moment | 74.72 MHz |
| 3 | weight select, multiply, shift, 48-bit add | 3-stage MAC pipeline | 109.53 MHz |
| 4 | `defect_avmm` at 50.43 MHz: row clamp, row × width, column add, RAM address | incremental row and column registers | 97.43 MHz |
| 5 | variable part select in the read path, inferred as a multiplier | constant 6:1 mux | 104.58 MHz |

Steps 0 to 3 measure `defect_top`. Steps 4 and 5 measure `defect_avmm` with the real image RAM. Every step kept the results bit-exact.
