# Register map of defect_avmm

32-bit Avalon-MM agent. Addresses are word addresses, so the byte address is the word address times 4. Reads are pipelined with a fixed latency of 2 cycles and `readdatavalid`. There is no `waitrequest`.

## Address ranges

| Word address | Region | Access |
|---|---|---|
| `0x00000` and up | image RAM, 4 pixels per word, pixel 0 in bits 7:0, row by row | W |
| `0x20000` to `0x20009` | registers | see below |
| `0x20800 + 8*b + w` | result of block b, word w | R |

## Registers

| Offset | Name | Access | Description |
|---|---|---|---|
| 0 | CTRL | W | bit 0 start, bit 1 interrupt enable, bit 2 clear done |
| 1 | STATUS | R | bit 0 busy, bit 1 done |
| 2 | IMG_W | RW | image width, 50 to MAX_W |
| 3 | IMG_H | RW | image height, 50 to MAX_H |
| 4 | T1 | RW | signed Pass 1 threshold, reset value 1 |
| 5 | N_BLK | R | blocks in the image |
| 6 | CYCLES | R | cycles of the last run |
| 7 | N_DEF | R | defective blocks in the last run |
| 8 | ID | R | `0x44463241` |
| 9 | CONFIG | R | bits 31:20 MAX_H, 19:8 MAX_W, 7:0 NP |

Reading CTRL returns the interrupt enable in bit 1. The interrupt output is high while done and interrupt enable are both set.

## Result words

| Word | Content |
|---|---|
| 0 | bit 0 defect, bits 3:1 class, bit 4 Pass 2 valid |
| 1 | Pass 1 logit, sign extended |
| 2 to 7 | Pass 2 logits 0 to 5, sign extended, valid only when bit 4 of word 0 is set |

Classes: 0 crazing, 1 inclusion, 2 patches, 3 pitted_surface, 4 rolled-in_scale, 5 scratches.

## Software sequence

1. Write the image to the image RAM.
2. Write IMG_W, IMG_H and T1.
3. Write 1 to CTRL, or 3 to also enable the interrupt.
4. Wait for STATUS bit 1 or the interrupt.
5. Read N_BLK, then the result words of each block.
