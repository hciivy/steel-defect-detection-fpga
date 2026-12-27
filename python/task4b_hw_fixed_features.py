import argparse
import json
import os
import time
import warnings

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from task3_baseline_svm_rf import CLASS_NAMES, crop_blocks, index_images, split_by_image

N_PIX = 2500
MU_M, MU_SH = 429497, 30  # mu = round(S1 / 2500)
BITS = {"S1": (20, False), "A2": (26, False), "A3": (33, True), "A4": (40, False),  # (bits, signed)
        "GX": (20, False), "GY": (20, False), "LBP": (12, False)}
LBPC = [f"LBP{i}" for i in range(10)]
INT_COLS = ["S1", "A2", "A3", "A4", "GX", "GY"] + LBPC
HW16 = ["mean", "var", "m3", "m4"] + [f"lbp_bin{i}" for i in range(10)] + ["grad_dx", "grad_dy"]
LOG_COLS = ["var", "m3", "m4", "grad_dx", "grad_dy"]
METRICS = ["p1_f1", "p1_auc", "p2_f1macro", "e2e_acc", "fn_inclusion", "fn_rolled"]


# up to 2 transitions gives bin = number of ones, otherwise bin 9
def uniform_lut(P=8):
    lut = np.zeros(1 << P, dtype=np.int64)
    for c in range(1 << P):
        b = [(c >> i) & 1 for i in range(P)]
        trans = sum(b[i] != b[(i + 1) % P] for i in range(P))
        lut[c] = sum(b) if trans <= 2 else P + 1
    return lut


LUT = uniform_lut()
# 8 LBP neighbors (dy, dx)
NEIGH = [(0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1), (1, 0), (1, 1)]


def lbp_map(img):
    p = np.pad(img, 1, mode="edge")
    h, w = img.shape
    code = np.zeros((h, w), dtype=np.int64)
    for k, (dy, dx) in enumerate(NEIGH):
        nb = p[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
        code |= (nb >= img).astype(np.int64) << k
    return LUT[code]


def block_int_features(blk, lbp_blk):
    x = blk.astype(np.int64).ravel()
    assert x.size == N_PIX, f"block has {x.size} pixels, the specification assumes {N_PIX}"
    s1 = int(x.sum())
    mu = (s1 * MU_M + (1 << (MU_SH - 1))) >> MU_SH
    d = x - mu
    b = blk.astype(np.int64)
    r = {"S1": s1, "A2": int((d * d).sum()), "A3": int((d ** 3).sum()), "A4": int((d ** 4).sum()),
         "GX": int(np.abs(np.diff(b, axis=1)).sum()), "GY": int(np.abs(np.diff(b, axis=0)).sum())}
    cnt = np.bincount(lbp_blk.ravel(), minlength=10)
    r.update({f"LBP{i}": int(cnt[i]) for i in range(10)})
    return r


def build_int_table(labels, img_dir, cache):
    if os.path.exists(cache):
        print(f"Reading cache: {cache}")
        return pd.read_csv(cache)
    paths = index_images(img_dir)
    recs, t0 = [], time.time()
    ids = labels["image_id"].unique()
    for n, iid in enumerate(ids):
        if iid not in paths:
            continue
        img = np.array(Image.open(paths[iid]).convert("L")).astype(np.int64)
        lm = lbp_map(img)
        lb = dict(crop_blocks(lm, 4))
        for idx, blk in crop_blocks(img, 4):
            recs.append({"image_id": iid, "block_idx": idx, **block_int_features(blk, lb[idx])})
        if (n + 1) % 300 == 0:
            print(f"  {n + 1}/{len(ids)} images ({time.time() - t0:.0f}s)")
    out = pd.DataFrame(recs)
    out.to_csv(cache, index=False)
    print(f"Saved: {cache} ({len(out)} blocks)")
    return out


def check_bits(t):
    rep = {}
    for k, (w, signed) in BITS.items():
        cols = LBPC if k == "LBP" else [k]
        v = t[cols].to_numpy(dtype=object)
        mx = max(abs(int(a)) for a in v.ravel())
        need = mx.bit_length() + (1 if signed else 0)
        rep[k] = {"spec_bits": w, "signed": signed, "max_abs": mx, "bits_needed_measured": need}
        if need > w:
            raise SystemExit(f"{k}: needs {need} bits > specified {w} bits")
    return rep


# leading one log2 approximation, same as hw16q_pack
def lod(v, fb):
    v = np.asarray(v, dtype=object)
    out = np.zeros(v.shape, dtype=np.int64)
    for i, a in enumerate(v.ravel()):
        a = int(a)
        if a <= 0:
            continue
        e = a.bit_length() - 1
        m = (a >> (e - fb)) if e >= fb else (a << (fb - e))
        out.ravel()[i] = (e << fb) | (m & ((1 << fb) - 1))
    return out


def slog(v, fn):
    v = np.asarray(v, dtype=np.int64)
    return np.sign(v) * fn(np.abs(v))


# each feature set: (matrix, reference set)
def feat_sets(df, fbs):
    lbp_hw = df[LBPC].to_numpy(float)
    fl = df[HW16].copy()
    for c in LOG_COLS:
        fl[c] = np.sign(fl[c]) * np.log2(1.0 + np.abs(fl[c]))
    F = fl.to_numpy(float)
    Qlbp = F.copy()
    Qlbp[:, 4:14] = lbp_hw
    exact = lambda a: np.where(a > 0, np.log2(np.maximum(a, 1).astype(float)), 0.0)

    def q(fn, scale=1.0):
        cols = [df["S1"].to_numpy(float),
                fn(df["A2"].to_numpy(np.int64)) * scale,
                slog(df["A3"], fn) * scale,
                fn(df["A4"].to_numpy(np.int64)) * scale]
        g = [fn(df[c].to_numpy(np.int64)) * scale for c in ("GX", "GY")]
        return np.column_stack(cols + [lbp_hw] + g).astype(float)

    sets = {"F_float": (F, "F_float"), "Q_lbp": (Qlbp, "F_float"), "Q_exact": (q(exact), "Q_lbp")}
    for fb in fbs:
        sets[f"Q_lod{fb}"] = (q(lambda a, fb=fb: lod(a, fb), 1.0 / (1 << fb)), "Q_exact")
    return sets


def mlp(h, alpha, seed, a):
    return Pipeline([("sc", StandardScaler()),
                     ("clf", MLPClassifier(hidden_layer_sizes=(h,), activation="relu", solver="adam",
                                           alpha=alpha, learning_rate_init=1e-3, batch_size=256,
                                           max_iter=a.mlp_iter, n_iter_no_change=10, tol=1e-4,
                                           random_state=seed))])


def run(X, df, tr, te, seed, a):
    ybtr, ybte = df["binary_label"].values[tr], df["binary_label"].values[te]
    yc, img_cls = df["class_id"].values, df["image_id"].str.rsplit("_", n=1).str[0].values[te]
    Xtr, Xte = X[tr], X[te]
    p1 = mlp(a.hidden, a.alpha, seed, a).fit(Xtr, ybtr, clf__sample_weight=compute_sample_weight("balanced", ybtr))
    pred, score = p1.predict(Xte), p1.predict_proba(Xte)[:, 1]
    ptr, pte = ybtr == 1, ybte == 1
    yctr, ycte = yc[tr][ptr], yc[te]
    p2 = mlp(a.hidden, a.alpha, seed, a).fit(Xtr[ptr], yctr, clf__sample_weight=compute_sample_weight("balanced", yctr))
    pred_cls = np.full(len(te), -1)
    if (pred == 1).any():
        pred_cls[pred == 1] = p2.predict(Xte[pred == 1])
    correct = np.where(ybte == 0, pred == 0, (pred == 1) & (pred_cls == ycte))
    fn = lambda c: float((pred[pte & (img_cls == c)] == 0).mean())
    return {"p1_f1": f1_score(ybte, pred), "p1_auc": roc_auc_score(ybte, score),
            "p2_f1macro": f1_score(ycte[pte], p2.predict(Xte[pte]), average="macro"),
            "e2e_acc": float(correct.mean()), "fn_inclusion": fn("inclusion"),
            "fn_rolled": fn("rolled-in_scale")}, p1, p2, Xte, pte


def export(p1, p2, Xte, pte, path, meta):
    def one(m, Xc):
        sc, clf = m.named_steps["sc"], m.named_steps["clf"]
        W0, b0 = clf.coefs_[0], clf.intercepts_[0]
        folded = [(W0 / sc.scale_[:, None], b0 - (sc.mean_ / sc.scale_) @ W0),
                  (clf.coefs_[1], clf.intercepts_[1])]
        h = np.maximum(Xc @ folded[0][0] + folded[0][1], 0) @ folded[1][0] + folded[1][1]
        ref = np.maximum(sc.transform(Xc) @ W0 + b0, 0) @ clf.coefs_[1] + clf.intercepts_[1]
        return {"classes": clf.classes_.tolist(), "scaler_mean": sc.mean_.tolist(),
                "scaler_scale": sc.scale_.tolist(),
                "layers_folded": [{"W": W.tolist(), "b": b.tolist()} for W, b in folded],
                "fold_check_max_abs_err": float(np.abs(h - ref).max())}
    doc = {**meta, "convention": "o = ReLU(x @ W1 + b1) @ W2 + b2, x = HW16Q vector (LOD code divided by 2^FB)",
           "pass1_decision": "o[0] > 0", "pass2_decision": "classes[argmax(o)]",
           "pass1": one(p1, Xte), "pass2": one(p2, Xte[pte])}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1)
    return max(doc["pass1"]["fold_check_max_abs_err"], doc["pass2"]["fold_check_max_abs_err"])


def summarize(res, names, refs):
    print(f"\nMLP{A.hidden} 2-pass, alpha={A.alpha} fixed | mean ± std over seeds")
    print(f"{'features':<10}" + "".join(f"{m:>15}" for m in METRICS))
    for n in names:
        r = res[res["set"] == n]
        print(f"{n:<10}" + "".join(f"{r[m].mean():>8.3f}±{r[m].std():<6.3f}" for m in METRICS))
    print("\nPaired Δ against the reference row")
    for n in names:
        if refs[n] == n:
            continue
        c = res[res["set"] == n].set_index("seed")[METRICS]
        b = res[res["set"] == refs[n]].set_index("seed")[METRICS]
        d = c - b
        print(f"{n:<10}vs {refs[n]:<8}" + "".join(f"{d[m].mean():>+8.3f}±{d[m].std():<6.3f}" for m in METRICS))
    last = f"Q_lod{A.export_fb}" if f"Q_lod{A.export_fb}" in names else names[-1]
    c = res[res["set"] == last].set_index("seed")[METRICS]
    b = res[res["set"] == "F_float"].set_index("seed")[METRICS]
    d = c - b
    print(f"{'TOTAL':<10}{last} vs F_float" + "".join(f"{d[m].mean():>+8.3f}±{d[m].std():<6.3f}" for m in METRICS))


def main():
    global A
    p = argparse.ArgumentParser()
    p.add_argument("--img-dir", required=True)
    p.add_argument("--features-csv", default=os.path.join("outputs", "block_features_ext.csv"))
    p.add_argument("--out-dir", default=os.path.join("outputs", "task4b"))
    p.add_argument("--fb", type=int, nargs="+", default=[0, 2, 4, 6], help="LOD fraction bits")
    p.add_argument("--export-fb", type=int, default=4)
    p.add_argument("--hidden", type=int, default=16)
    p.add_argument("--alpha", type=float, default=1e-2)
    p.add_argument("--mlp-iter", type=int, default=300)
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--n-seeds", type=int, default=5)
    A = a = p.parse_args()
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    os.makedirs(os.path.join(a.out_dir, "weights"), exist_ok=True)

    base = pd.read_csv(a.features_csv)
    it = build_int_table(base[["image_id", "block_idx"]], a.img_dir, os.path.join(a.out_dir, "hw_features_int.csv"))
    df = base.merge(it, on=["image_id", "block_idx"], how="inner").reset_index(drop=True)
    if len(df) != len(base):
        print(f"[warning] only {len(df)}/{len(base)} blocks joined (missing images?)")
    bits = check_bits(df)
    spec = {"N": N_PIX, "mu": f"(S1 * {MU_M} + 2^{MU_SH - 1}) >> {MU_SH}", "lbp": "3x3 integer, >=, edge replicate, uniform 10 bins",
            "lod": "e*2^FB + the FB bits after the leading one, 0 -> 0", "export_fb": a.export_fb, "bits": bits}
    with open(os.path.join(a.out_dir, "hw_feature_spec.json"), "w", encoding="utf-8") as f:
        json.dump(spec, f, indent=1)
    print("Bit widths (specified / measured):", {k: f"{v['spec_bits']}/{v['bits_needed_measured']}" for k, v in bits.items()})

    sk = df[[f"lbp_bin{i}" for i in range(10)]].to_numpy(float)
    hw = df[LBPC].to_numpy(float) / N_PIX
    print(f"Hardware LBP vs skimage: mean |Δ density| {np.abs(sk - hw).mean():.4f}, "
          f"worst bin {int(np.abs(sk - hw).mean(0).argmax())}")

    sets = feat_sets(df, a.fb)
    names, refs = list(sets), {k: (v[1] if k != "F_float" else k) for k, v in sets.items()}
    rows, out_csv = [], os.path.join(a.out_dir, "q_results.csv")
    for seed in range(a.n_seeds):
        trd, ted = split_by_image(df, a.test_size, seed)
        key = df["image_id"] + "#" + df["block_idx"].astype(str)
        tr = np.where(key.isin(trd["image_id"] + "#" + trd["block_idx"].astype(str)))[0]
        te = np.where(key.isin(ted["image_id"] + "#" + ted["block_idx"].astype(str)))[0]
        for n in names:
            t0 = time.time()
            r, p1, p2, Xte, pte = run(sets[n][0], df, tr, te, seed, a)
            if n == f"Q_lod{a.export_fb}":
                r["fold_err"] = export(p1, p2, Xte, pte,
                                       os.path.join(a.out_dir, "weights", f"mlp{a.hidden}_{n}_seed{seed}.json"),
                                       {"model": f"mlp{a.hidden}", "features": n, "seed": seed, "spec": spec})
            rows.append({"seed": seed, "set": n, **r})
            pd.DataFrame(rows).to_csv(out_csv, index=False)
            print(f"seed {seed} | {n:<8} | p1_f1={r['p1_f1']:.3f} auc={r['p1_auc']:.3f} "
                  f"p2={r['p2_f1macro']:.3f} e2e={r['e2e_acc']:.3f} | {time.time() - t0:.0f}s")
    res = pd.DataFrame(rows)
    print(f"\nSaved: {out_csv}")
    if "fold_err" in res:
        print(f"Scaler folding check: max |err| = {res['fold_err'].max():.2e}")
    summarize(res, names, refs)


if __name__ == "__main__":
    main()
