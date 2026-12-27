import argparse
import json
import os

import numpy as np
import pandas as pd
from PIL import Image

from task3_baseline_svm_rf import index_images
from task4b_hw_fixed_features import block_int_features, lbp_map

BLK = 50
FIELDS = ["S1", "A2", "A3", "A4"] + [f"LBP{i}" for i in range(10)] + ["GX", "GY"]
BITS = {"S1": (20, 0), "A2": (26, 0), "A3": (33, 1), "A4": (40, 0), "GX": (20, 0), "GY": (20, 0)}
RAW_W = 41


def tw(v, bits):
    if not -(1 << (bits - 1)) <= v < (1 << (bits - 1)):
        raise ValueError(f"{v} does not fit {bits} bits")
    return f"{v & ((1 << bits) - 1):0{(bits + 3) // 4}x}"


def from_tw(s, bits):
    v = int(s, 16)
    return v - (1 << bits) if v >> (bits - 1) else v


# the last block is shifted back to the edge
def origins(n_pix):
    nb = -(-n_pix // BLK)
    return [min(b * BLK, n_pix - BLK) for b in range(nb)]


def tile_features(img):
    h, w = img.shape
    lm = lbp_map(img)
    out, blk = [], 0
    for y0 in origins(h):
        for x0 in origins(w):
            out.append((blk, y0, x0, block_int_features(img[y0:y0 + BLK, x0:x0 + BLK], lm[y0:y0 + BLK, x0:x0 + BLK])))
            blk += 1
    return out


def lod(v, fb):
    if v <= 0:
        return 0
    e = v.bit_length() - 1
    m = (v >> (e - fb)) if e >= fb else (v << (fb - e))
    return (e << fb) | (m & ((1 << fb) - 1))


def to_x(r, fb):
    s3 = -1 if r["A3"] < 0 else 1
    return ([r["S1"], lod(r["A2"], fb), s3 * lod(abs(r["A3"]), fb), lod(r["A4"], fb)]
            + [r[f"LBP{i}"] for i in range(10)] + [lod(r["GX"], fb), lod(r["GY"], fb)])


def mlp_pass(x, q):
    c, e, E = q["c_offset_per_input"], q["e_per_input"], q["E"]
    W1, b1, W2, b2 = q["W1q"], q["b1q"], q["W2q"], q["b2q"]
    H, K = len(b1), len(b2)
    xc = [x[i] - c[i] for i in range(16)]
    acc = [sum((xc[i] * W1[i][j]) << (E - e[i]) for i in range(16)) + b1[j] for j in range(H)]
    sh, hmax = q["relu_shift_sh"], (1 << q["abits"]) - 1
    h = [min((max(a, 0) + ((1 << sh) >> 1)) >> sh, hmax) for a in acc]
    return [sum(h[j] * W2[j][k] for j in range(H)) + b2[k] for k in range(K)]


def decide(x, g):
    o1 = mlp_pass(x, g["pass1"])
    if o1[0] <= 0:
        return -1
    o2 = mlp_pass(x, g["pass2"])
    k = max(range(len(o2)), key=lambda i: (o2[i], -i))
    return g["pass2"]["classes"][k]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--img-dir", required=True)
    p.add_argument("--width", type=int, required=True)
    p.add_argument("--height", type=int, required=True)
    p.add_argument("--n-img", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--int-csv", default=os.path.join("outputs", "task4b", "hw_features_int.csv"))
    p.add_argument("--golden-json", default=os.path.join("outputs", "task4c", "golden", "mlp_q_seed0.json"))
    p.add_argument("--rtl-dir", default=os.path.join("..", "mem"))
    p.add_argument("--n-check", type=int, default=10, help="200x200 images used by the self check")
    a = p.parse_args()
    if a.width < BLK or a.height < BLK:
        raise SystemExit(f"Images must be >= {BLK}x{BLK}")

    with open(a.golden_json, encoding="utf-8") as f:
        g = json.load(f)
    fb = g["lod_fb"]
    with open(os.path.join(a.rtl_dir, "tv_info.txt"), encoding="utf-8") as f:
        lines = f.read().splitlines()
    keys = [l.split(" ", 1)[1] for l in lines[lines.index("vector b <-> block:") + 1:] if l.strip()]
    with open(os.path.join(a.rtl_dir, "tv_final.mem")) as f:
        final_of = dict(zip(keys, [from_tw(l.strip(), 4) for l in f if l.strip()]))
    test_imgs = list(dict.fromkeys(k.split("#")[0] for k in keys))
    paths = index_images(a.img_dir)
    load = lambda iid: np.array(Image.open(paths[iid]).convert("L")).astype(np.int64)

    df = pd.read_csv(a.int_csv)
    df["key"] = df["image_id"] + "#" + df["block_idx"].astype(str)
    df = df.set_index("key")
    # self check on 200x200 images
    bad_f = bad_y = 0
    for iid in test_imgs[:a.n_check]:
        for blk, _, _, r in tile_features(load(iid)):
            k = f"{iid}#{blk}"
            bad_f += r != {c: int(df.at[k, c]) for c in FIELDS}
            bad_y += decide(to_x(r, fb), g) != final_of[k]
    print(f"Self check on {min(a.n_check, len(test_imgs))} images 200x200: {bad_f} feature mismatches, {bad_y} result mismatches")
    if bad_f or bad_y:
        raise SystemExit("The general golden path does not match the original golden")

    # tile test images into W x H mosaics
    rng = np.random.default_rng(a.seed)
    W, H = a.width, a.height
    ys, xs = origins(H), origins(W)
    pix, feat, fin, info = [], [], [], []
    for n in range(a.n_img):
        canvas = np.zeros((H, W), dtype=np.int64)
        used = []
        for ty in range(0, H, 200):
            for tx in range(0, W, 200):
                iid = test_imgs[int(rng.integers(len(test_imgs)))]
                used.append(iid)
                t = load(iid)
                canvas[ty:ty + 200, tx:tx + 200] = t[:min(200, H - ty), :min(200, W - tx)]
        pix += canvas.ravel().tolist()
        for blk, y0, x0, r in tile_features(canvas):
            for c, (bits, sg) in BITS.items():
                if abs(r[c]).bit_length() + sg > bits:
                    raise SystemExit(f"image {n} block {blk}: {c} exceeds {bits} bits")
            feat += [r[c] for c in FIELDS]
            fin.append(decide(to_x(r, fb), g))
            info.append(f"{n} {blk} y0={y0} x0={x0}")
        info.append(f"{n} tiles: {' '.join(used)}")

    pre = os.path.join(a.rtl_dir, "tv_any")
    with open(pre + ".mem", "w") as f:
        f.write("\n".join(f"{v:02x}" for v in pix) + "\n")
    with open(pre + "_feat.mem", "w") as f:
        f.write("\n".join(tw(v, RAW_W) for v in feat) + "\n")
    with open(pre + "_final.mem", "w") as f:
        f.write("\n".join(tw(v, 4) for v in fin) + "\n")
    with open(pre + "_info.txt", "w", encoding="utf-8") as f:
        f.write(f"{W}x{H}, {len(xs)}x{len(ys)} = {len(xs) * len(ys)} blocks/image, x origins {xs}, y origins {ys}\n")
        f.write("\n".join(info) + "\n")
    n_def = sum(v != -1 for v in fin)
    print(f"Wrote {a.n_img} images {W}x{H} ({len(xs)}x{len(ys)} = {len(xs) * len(ys)} blocks/image, "
          f"x origins {xs}, y origins {ys}), {n_def}/{len(fin)} blocks flagged")
    print(f"Testbench: vsim -c tb_defect_top -gW_B={W} -gH_B={H} -gN_B={a.n_img}")


if __name__ == "__main__":
    main()
