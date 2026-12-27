import argparse
import os

import pandas as pd

FIELDS = ["S1", "A2", "A3", "A4"] + [f"LBP{i}" for i in range(10)] + ["GX", "GY"]
RAW_W = 41


def tw(v, bits):
    if not -(1 << (bits - 1)) <= v < (1 << (bits - 1)):
        raise ValueError(f"{v} does not fit {bits} bits")
    return f"{v & ((1 << bits) - 1):0{(bits + 3) // 4}x}"


def from_tw(s, bits):
    v = int(s, 16)
    return v - (1 << bits) if v >> (bits - 1) else v


def lod(v, fb):
    if v <= 0:
        return 0
    e = v.bit_length() - 1
    m = (v >> (e - fb)) if e >= fb else (v << (fb - e))
    return (e << fb) | (m & ((1 << fb) - 1))


# same as hw16q_pack
def to_x(r, fb):
    s3 = -1 if r["A3"] < 0 else 1
    return ([r["S1"], lod(r["A2"], fb), s3 * lod(abs(r["A3"]), fb), lod(r["A4"], fb)]
            + [r[f"LBP{i}"] for i in range(10)] + [lod(r["GX"], fb), lod(r["GY"], fb)])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--int-csv", default=os.path.join("outputs", "task4b", "hw_features_int.csv"))
    p.add_argument("--rtl-dir", default=os.path.join("..", "mem"))
    p.add_argument("--fb", type=int, default=4)
    p.add_argument("--x-w", type=int, default=21, help="X_TV_W in mlp_q_pkg.sv")
    a = p.parse_args()

    with open(os.path.join(a.rtl_dir, "tv_info.txt"), encoding="utf-8") as f:
        lines = f.read().splitlines()
    keys = [l.split(" ", 1)[1] for l in lines[lines.index("vector b <-> block:") + 1:] if l.strip()]
    df = pd.read_csv(a.int_csv)
    df["key"] = df["image_id"] + "#" + df["block_idx"].astype(str)
    df = df.set_index("key")
    miss = [k for k in keys if k not in df.index]
    if miss:
        raise SystemExit(f"{len(miss)} blocks missing from {a.int_csv}, e.g. {miss[:3]}")
    rows = [{c: int(df.at[k, c]) for c in FIELDS} for k in keys]

    with open(os.path.join(a.rtl_dir, "tv_raw.mem"), "w") as f:
        f.write("\n".join(tw(r[c], RAW_W) for r in rows for c in FIELDS) + "\n")

    with open(os.path.join(a.rtl_dir, "tv_x.mem")) as f:
        tvx = [from_tw(l.strip(), a.x_w) for l in f if l.strip()]
    bad = sum(to_x(r, a.fb) != tvx[b * 16:(b + 1) * 16] for b, r in enumerate(rows))
    print(f"Wrote {os.path.join(a.rtl_dir, 'tv_raw.mem')}: {len(rows)} vectors x 16 words of {RAW_W} bits")
    print(f"Python LOD from tv_raw against tv_x.mem: {'100% MATCH' if bad == 0 else f'{bad} vectors DIFFER'}")
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
