import argparse
import json
import os

import pandas as pd

N_IN = 16


# integer to two's complement hex
def tw(v, bits):
    lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    if not lo <= v <= hi:
        raise ValueError(f"{v} does not fit {bits} signed bits")
    return f"{v & ((1 << bits) - 1):0{(bits + 3) // 4}x}"


def from_tw(s, bits):
    v = int(s, 16)
    return v - (1 << bits) if v >> (bits - 1) else v


def sbits(lo, hi):
    b = 1
    while not (-(1 << (b - 1)) <= lo and hi <= (1 << (b - 1)) - 1):
        b += 1
    return b


def need_bits(vals):
    return sbits(min(vals), max(vals))


def write_mem(path, vals, bits):
    with open(path, "w") as f:
        f.write("\n".join(tw(int(v), bits) for v in vals) + "\n")


def read_mem(path, bits):
    with open(path) as f:
        return [from_tw(l.strip(), bits) for l in f if l.strip()]


def input_ranges(fb):
    code = lambda bits: (bits - 1) * (1 << fb) + (1 << fb) - 1
    hi = [637500, code(26), code(32), code(40)] + [2500] * 10 + [code(20), code(20)]
    lo = [0, 0, -code(32), 0] + [0] * 10 + [0, 0]
    return lo, hi


# integer network, read back from the .mem files
def forward(x, P):
    xc = [x[i] - P["c"][i] for i in range(N_IN)]
    acc = [sum((xc[i] * P["w1"][i * P["H"] + j]) << P["lsh"][i] for i in range(N_IN)) + P["b1"][j]
           for j in range(P["H"])]
    rnd, hmax = (1 << P["sh"]) >> 1, (1 << P["abits"]) - 1
    h = [min((max(a, 0) + rnd) >> P["sh"], hmax) for a in acc]
    o = [sum(h[j] * P["w2"][j * P["K"] + k] for j in range(P["H"])) + P["b2"][k] for k in range(P["K"])]
    return acc, h, o


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--golden-dir", default=os.path.join("outputs", "task4c", "golden"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", default=os.path.join("..", "mem"))
    p.add_argument("--pkg-dir", default=os.path.join("..", "rtl"))
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    with open(os.path.join(a.golden_dir, f"mlp_q_seed{a.seed}.json"), encoding="utf-8") as f:
        g = json.load(f)
    tv = pd.read_csv(os.path.join(a.golden_dir, f"vectors_seed{a.seed}.csv"))
    fb = g["lod_fb"]
    names = g["pass1"]["inputs"]
    lo, hi = input_ranges(fb)
    x_w = [sbits(lo[i], hi[i]) - (0 if lo[i] < 0 else 1) for i in range(N_IN)]
    x_signed = [1 if lo[i] < 0 else 0 for i in range(N_IN)]
    x_tv_w = max(sbits(lo[i], hi[i]) for i in range(N_IN))

    P, pkg_pass = {}, []
    for tag in ("pass1", "pass2"):
        q = g[tag]
        H = len(q["b1q"])
        K = len(q["b2q"])
        if tag == "pass2" and q["classes"] != list(range(K)):
            raise SystemExit(f"classes Pass 2 = {q['classes']}, must be 0..{K - 1} so that argmax == class_id")
        c, e, E = q["c_offset_per_input"], q["e_per_input"], q["E"]
        lsh = [E - ei for ei in e]
        xc_w = [sbits(lo[i] - c[i], hi[i] - c[i]) for i in range(N_IN)]
        w1 = [q["W1q"][i][j] for i in range(N_IN) for j in range(H)]
        w2 = [q["W2q"][j][k] for j in range(H) for k in range(K)]
        b1w, b2w = need_bits(q["b1q"]), need_bits(q["b2q"])
        a1w, a2w = q["acc1_bits_worst_case"], q["acc2_bits_worst_case"]
        n = "p1" if tag == "pass1" else "p2"
        write_mem(os.path.join(a.out_dir, f"{n}_w1.mem"), w1, q["wbits"])
        write_mem(os.path.join(a.out_dir, f"{n}_b1.mem"), q["b1q"], b1w)
        write_mem(os.path.join(a.out_dir, f"{n}_w2.mem"), w2, q["wbits"])
        write_mem(os.path.join(a.out_dir, f"{n}_b2.mem"), q["b2q"], b2w)
        P[n] = {"c": c, "lsh": lsh, "sh": q["relu_shift_sh"], "abits": q["abits"], "H": H, "K": K,
                "w1": read_mem(os.path.join(a.out_dir, f"{n}_w1.mem"), q["wbits"]),
                "b1": read_mem(os.path.join(a.out_dir, f"{n}_b1.mem"), b1w),
                "w2": read_mem(os.path.join(a.out_dir, f"{n}_w2.mem"), q["wbits"]),
                "b2": read_mem(os.path.join(a.out_dir, f"{n}_b2.mem"), b2w),
                "a1w": a1w, "a2w": a2w}
        N = n.upper()
        arr = lambda v: "'{" + ", ".join(str(int(x)) for x in v) + "}"
        pkg_pass.append(f"""  localparam int {N}_N_OUT   = {K};
  localparam int {N}_E       = {E};
  localparam int {N}_SH      = {q['relu_shift_sh']};  //right shift after ReLU
  localparam int {N}_E2      = {q['e2']};
  localparam int {N}_B1_W    = {b1w};
  localparam int {N}_B2_W    = {b2w};
  localparam int {N}_ACC1_W  = {a1w};
  localparam int {N}_ACC2_W  = {a2w};
  localparam int {N}_LSH  [N_IN] = {arr(lsh)};  //left shift of the lane i product
  localparam int {N}_C    [N_IN] = {arr(c)};  //constant subtracted per lane
  localparam int {N}_XC_W [N_IN] = {arr(xc_w)};
""")

    pkg = f"""package mlp_q_pkg;
  //lane order: {', '.join(names)}
  localparam int N_IN    = {N_IN};
  localparam int N_HID   = {len(g['pass1']['b1q'])};
  localparam int WBITS   = {g['pass1']['wbits']};
  localparam int ABITS   = {g['pass1']['abits']};
  localparam int LOD_FB  = {fb};
  localparam int X_W      [N_IN] = '{{{', '.join(map(str, x_w))}}};
  localparam bit X_SIGNED [N_IN] = '{{{', '.join(map(str, x_signed))}}};
  localparam int X_TV_W   = {x_tv_w};  //width of one lane of x
  localparam int N_TV     = {len(tv)};
{''.join(pkg_pass)}endpackage
"""
    with open(os.path.join(a.pkg_dir, "mlp_q_pkg.sv"), "w", encoding="utf-8") as f:
        f.write(pkg)

    X = tv[names].astype(int).values.tolist()
    write_mem(os.path.join(a.out_dir, "tv_x.mem"), [v for r in X for v in r], x_tv_w)
    for n in ("p1", "p2"):
        H, K = P[n]["H"], P[n]["K"]
        write_mem(os.path.join(a.out_dir, f"tv_{n}_acc1.mem"),
                  [int(r[f"{n}_acc{j}"]) for _, r in tv.iterrows() for j in range(H)], P[n]["a1w"])
        write_mem(os.path.join(a.out_dir, f"tv_{n}_h.mem"),
                  [int(r[f"{n}_h{j}"]) for _, r in tv.iterrows() for j in range(H)], P[n]["abits"] + 1)
        write_mem(os.path.join(a.out_dir, f"tv_{n}_o.mem"),
                  [int(r[f"{n}_o{k}"]) for _, r in tv.iterrows() for k in range(K)], P[n]["a2w"])
    write_mem(os.path.join(a.out_dir, "tv_final.mem"), tv["final"].astype(int).tolist(), 4)
    with open(os.path.join(a.out_dir, "tv_info.txt"), "w", encoding="utf-8") as f:
        f.write(f"seed {a.seed}, {len(tv)} vectors (test blocks, not in the training set)\n")
        f.write("lane: " + ", ".join(f"{i}={nm}" for i, nm in enumerate(names)) + "\n")
        f.write("tv_p*_h.mem holds ABITS+1 bits (two's complement, always >= 0)\n")
        f.write("vector b <-> block:\n" + "\n".join(f"{b} {k}" for b, k in enumerate(tv["block_key"])) + "\n")

    # read the .mem files back, recompute and compare with the CSV
    Xr = read_mem(os.path.join(a.out_dir, "tv_x.mem"), x_tv_w)
    fin = read_mem(os.path.join(a.out_dir, "tv_final.mem"), 4)
    bad = 0
    for b, (_, r) in enumerate(tv.iterrows()):
        x = Xr[b * N_IN:(b + 1) * N_IN]
        out = {}
        for n in ("p1", "p2"):
            acc, h, o = forward(x, P[n])
            ok = (acc == [int(r[f"{n}_acc{j}"]) for j in range(P[n]["H"])]
                  and h == [int(r[f"{n}_h{j}"]) for j in range(P[n]["H"])]
                  and o == [int(r[f"{n}_o{k}"]) for k in range(P[n]["K"])])
            bad += not ok
            out[n] = o
        p1 = int(out["p1"][0] > 0)
        p2 = max(range(len(out["p2"])), key=lambda k: (out["p2"][k], -k))
        bad += (p2 if p1 else -1) != fin[b] or fin[b] != int(r["final"])
    print(f"Exported to: {a.out_dir}, package in {a.pkg_dir}")
    print(f"{len(tv)} vectors | .mem read back and recomputed: {'100% MATCH' if bad == 0 else f'{bad} ERRORS'}")
    print(f"Widths: X_TV_W={x_tv_w}, P1 acc1/acc2={P['p1']['a1w']}/{P['p1']['a2w']}, "
          f"P2 acc1/acc2={P['p2']['a1w']}/{P['p2']['a2w']}, WBITS={g['pass1']['wbits']}, ABITS={g['pass1']['abits']}")
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
