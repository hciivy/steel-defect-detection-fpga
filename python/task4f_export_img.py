import argparse
import os

import numpy as np
import pandas as pd
from PIL import Image

from task3_baseline_svm_rf import crop_blocks, index_images
from task4b_hw_fixed_features import block_int_features, lbp_map

FIELDS = ["S1", "A2", "A3", "A4"] + [f"LBP{i}" for i in range(10)] + ["GX", "GY"]
RAW_W = 41


def tw(v, bits):
    if not -(1 << (bits - 1)) <= v < (1 << (bits - 1)):
        raise ValueError(f"{v} does not fit {bits} bits")
    return f"{v & ((1 << bits) - 1):0{(bits + 3) // 4}x}"


def from_tw(s, bits):
    v = int(s, 16)
    return v - (1 << bits) if v >> (bits - 1) else v


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--img-dir", required=True)
    p.add_argument("--int-csv", default=os.path.join("outputs", "task4b", "hw_features_int.csv"))
    p.add_argument("--rtl-dir", default=os.path.join("..", "mem"))
    p.add_argument("--n-img", type=int, default=20)
    a = p.parse_args()

    with open(os.path.join(a.rtl_dir, "tv_info.txt"), encoding="utf-8") as f:
        lines = f.read().splitlines()
    keys = [l.split(" ", 1)[1] for l in lines[lines.index("vector b <-> block:") + 1:] if l.strip()]
    with open(os.path.join(a.rtl_dir, "tv_final.mem")) as f:
        fin = [from_tw(l.strip(), 4) for l in f if l.strip()]
    final_of = dict(zip(keys, fin))

    imgs = []
    for k in keys:
        iid = k.split("#")[0]
        if iid not in imgs:
            imgs.append(iid)
    imgs = imgs[:a.n_img]
    for iid in imgs:
        miss = [b for b in range(16) if f"{iid}#{b}" not in final_of]
        if miss:
            raise SystemExit(f"Image {iid} lacks blocks {miss} in tv_info.txt")

    df = pd.read_csv(a.int_csv)
    df["key"] = df["image_id"] + "#" + df["block_idx"].astype(str)
    df = df.set_index("key")
    paths = index_images(a.img_dir)

    pix, feat, final, bad = [], [], [], 0
    for iid in imgs:
        img = np.array(Image.open(paths[iid]).convert("L")).astype(np.int64)
        if img.shape != (200, 200):
            raise SystemExit(f"{iid}: size {img.shape}, expected 200x200")
        pix += img.ravel().tolist()
        lb = dict(crop_blocks(lbp_map(img), 4))
        for idx, blk in crop_blocks(img, 4):
            k = f"{iid}#{idx}"
            g = {c: int(df.at[k, c]) for c in FIELDS}
            # recompute from the image, must match the golden file
            bad += block_int_features(blk, lb[idx]) != g
            feat += [g[c] for c in FIELDS]
            final.append(final_of[k])

    with open(os.path.join(a.rtl_dir, "tv_img.mem"), "w") as f:
        f.write("\n".join(f"{v:02x}" for v in pix) + "\n")
    with open(os.path.join(a.rtl_dir, "tv_img_feat.mem"), "w") as f:
        f.write("\n".join(tw(v, RAW_W) for v in feat) + "\n")
    with open(os.path.join(a.rtl_dir, "tv_img_final.mem"), "w") as f:
        f.write("\n".join(tw(v, 4) for v in final) + "\n")
    with open(os.path.join(a.rtl_dir, "tv_img_info.txt"), "w", encoding="utf-8") as f:
        f.write(f"N_IMG {len(imgs)}\n" + "\n".join(f"{n} {iid}" for n, iid in enumerate(imgs)) + "\n")

    print(f"Wrote {len(imgs)} images to {a.rtl_dir}: tv_img.mem, tv_img_feat.mem, tv_img_final.mem, tv_img_info.txt")
    print(f"Features recomputed from images against hw_features_int.csv: {'100% MATCH' if bad == 0 else f'{bad} blocks DIFFER'}")
    print(f"For the testbench set N_A = {len(imgs)} (vsim -c tb_defect_top -gN_A={len(imgs)})")
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
