import argparse
import json
import os
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from task3_baseline_svm_rf import split_by_image
from task4b_hw_fixed_features import LBPC, lod

METRICS = ["p1_f1", "p1_auc", "p2_f1macro", "e2e_acc", "fn_inclusion", "fn_rolled"]
FORMULA = ["xc[i] = x[i] - c[i]",
           "acc1[j] = sum_i (xc[i] * W1q[i,j]) << (E - e[i]) + b1q[j]",
           "h[j] = min((max(acc1[j], 0) + 2^(sh-1)) >> sh, 2^A - 1)",
           "o[k] = sum_j h[j] * W2q[j,k] + b2q[k]"]
XNAMES = ["S1", "L_A2", "L_A3", "L_A4"] + LBPC + ["L_GX", "L_GY"]


def build_x(df, fb):
    sl = lambda v: np.sign(v.to_numpy(np.int64)) * lod(np.abs(v.to_numpy(np.int64)), fb)
    cols = [df["S1"].to_numpy(np.int64), lod(df["A2"].to_numpy(np.int64), fb), sl(df["A3"]),
            lod(df["A4"].to_numpy(np.int64), fb)]
    cols += [df[c].to_numpy(np.int64) for c in LBPC]
    cols += [lod(df["GX"].to_numpy(np.int64), fb), lod(df["GY"].to_numpy(np.int64), fb)]
    return np.column_stack(cols).astype(np.int64)


# largest |x| by specification, for accumulator width
def x_spec_max(fb):
    code = lambda bits: (bits - 1) * (1 << fb) + (1 << fb) - 1
    return np.array([637500, code(26), code(32), code(40)] + [2500] * 10 + [code(20), code(20)], dtype=object)


def train_mlp(X, y, h, alpha, seed, it):
    m = Pipeline([("sc", StandardScaler()),
                  ("clf", MLPClassifier(hidden_layer_sizes=(h,), activation="relu", solver="adam", alpha=alpha,
                                        learning_rate_init=1e-3, batch_size=256, max_iter=it,
                                        n_iter_no_change=10, tol=1e-4, random_state=seed))])
    return m.fit(X.astype(float), y, clf__sample_weight=compute_sample_weight("balanced", y))


def fold(m):
    sc, clf = m.named_steps["sc"], m.named_steps["clf"]
    W1, b1 = clf.coefs_[0], clf.intercepts_[0]
    return {"W1s": W1 / sc.scale_[:, None], "mu": sc.mean_, "b1": b1, "W1": W1, "s": sc.scale_,
            "W2": clf.coefs_[1], "b2": clf.intercepts_[1], "classes": clf.classes_}


# largest e such that round(maxabs * 2^e) still fits
def pow2_exp(maxabs, bits):
    lim = (1 << (bits - 1)) - 1
    if maxabs == 0:
        return 0
    e = int(np.floor(np.log2(lim / maxabs)))
    while round(maxabs * 2.0 ** e) > lim:
        e -= 1
    return e


# center: subtract c_i per lane, avoids a large cancelling bias
def quantize(fm, Xcal, wb, ab, pct, center):
    W1, W2, b2, classes = fm["W1s"], fm["W2"], fm["b2"], fm["classes"]
    c = np.round(fm["mu"]).astype(np.int64) if center else np.zeros(len(fm["mu"]), dtype=np.int64)
    b1 = fm["b1"] - ((fm["mu"] - c) / fm["s"]) @ fm["W1"]
    e = np.array([pow2_exp(np.abs(W1[i]).max(), wb) for i in range(W1.shape[0])])
    E = int(e.max())
    W1q = np.round(W1 * (2.0 ** e)[:, None]).astype(np.int64)
    b1q = np.round(b1 * 2.0 ** E).astype(np.int64)
    q = {"wbits": wb, "abits": ab, "c": c, "e": e.tolist(), "E": E, "W1q": W1q, "b1q": b1q, "classes": classes}
    acc = acc1_np(Xcal, q)
    hmax = float(np.percentile(np.maximum(acc, 0), pct)) if pct < 100 else float(np.maximum(acc, 0).max())
    sh = max(0, int(np.ceil(np.log2(max(hmax, 1) / ((1 << ab) - 1)))))
    e2 = pow2_exp(np.abs(W2).max(), wb)
    q.update(sh=sh, e2=e2, W2q=np.round(W2 * 2.0 ** e2).astype(np.int64),
             b2q=np.round(b2 * 2.0 ** (e2 + E - sh)).astype(np.int64))
    return q


def acc1_np(X, q):
    sh = (q["E"] - np.asarray(q["e"]))
    Wsh = q["W1q"] << sh[:, None]
    return (X - q["c"]) @ Wsh + q["b1q"]


def forward_np(X, q):
    acc = acc1_np(X, q)
    r = np.maximum(acc, 0)
    h = (r + ((1 << q["sh"]) >> 1)) >> q["sh"]
    h = np.minimum(h, (1 << q["abits"]) - 1)
    o = h @ q["W2q"] + q["b2q"]
    return acc, h, o


# unbounded Python integers, cross-checks the numpy version
def forward_py(x, q):
    e, E = q["e"], q["E"]
    H = q["W1q"].shape[1]
    xc = [int(x[i]) - int(q["c"][i]) for i in range(len(x))]
    acc = [sum(xc[i] * int(q["W1q"][i, j]) << (E - e[i]) for i in range(len(x))) + int(q["b1q"][j])
           for j in range(H)]
    hmax = (1 << q["abits"]) - 1
    rnd = (1 << q["sh"]) >> 1
    h = [min((max(a, 0) + rnd) >> q["sh"], hmax) for a in acc]
    o = [sum(h[j] * int(q["W2q"][j, k]) for j in range(H)) + int(q["b2q"][k]) for k in range(q["W2q"].shape[1])]
    return acc, h, o


# worst case accumulator width
def acc_bits(q, xmax):
    e, E = q["e"], q["E"]
    W1q = q["W1q"]
    lo = [-int(xmax[i]) if i == 2 else 0 for i in range(len(xmax))]
    xm = [max(abs(int(xmax[i]) - int(q["c"][i])), abs(lo[i] - int(q["c"][i]))) for i in range(len(xmax))]
    a1 = max(sum(xm[i] * abs(int(W1q[i, j])) << (E - e[i]) for i in range(len(xmax))) + abs(int(q["b1q"][j]))
             for j in range(W1q.shape[1]))
    hmax = (1 << q["abits"]) - 1
    a2 = max(sum(hmax * abs(int(q["W2q"][j, k])) for j in range(q["W2q"].shape[0])) + abs(int(q["b2q"][k]))
             for k in range(q["W2q"].shape[1]))
    return a1.bit_length() + 1, a2.bit_length() + 1


def decide(o, classes):
    if o.shape[1] == 1:
        return (o[:, 0] > 0).astype(int)
    return np.asarray(classes)[o.argmax(1)]


def metrics(pred, score, p2_pos_pred, ybte, ycte, img_cls, pred_cls):
    pte = ybte == 1
    correct = np.where(ybte == 0, pred == 0, (pred == 1) & (pred_cls == ycte))
    fn = lambda c: float((pred[pte & (img_cls == c)] == 0).mean())
    return {"p1_f1": f1_score(ybte, pred), "p1_auc": roc_auc_score(ybte, score),
            "p2_f1macro": f1_score(ycte[pte], p2_pos_pred, average="macro"),
            "e2e_acc": float(correct.mean()), "fn_inclusion": fn("inclusion"), "fn_rolled": fn("rolled-in_scale")}


def float_out(fm, X):
    z = (X - fm["mu"]) / fm["s"]
    return np.maximum(z @ fm["W1"] + fm["b1"], 0) @ fm["W2"] + fm["b2"]


def eval_float(f1m, f2m, Xte, ybte, ycte, img_cls):
    o1 = float_out(f1m, Xte)
    pred = (o1[:, 0] > 0).astype(int)
    o2 = float_out(f2m, Xte)
    pc = np.asarray(f2m["classes"])[o2.argmax(1)]
    return metrics(pred, o1[:, 0], pc[ybte == 1], ybte, ycte, img_cls, np.where(pred == 1, pc, -1))


def eval_q(q1, q2, Xte, ybte, ycte, img_cls):
    _, _, o1 = forward_np(Xte, q1)
    pred = decide(o1, q1["classes"])
    _, _, o2 = forward_np(Xte, q2)
    pc = decide(o2, q2["classes"])
    return metrics(pred, o1[:, 0], pc[ybte == 1], ybte, ycte, img_cls, np.where(pred == 1, pc, -1))


def export(q1, q2, Xte, keys, seed, a, xmax, out):
    acc1, h1, o1 = forward_np(Xte, q1)
    acc2, h2, o2 = forward_np(Xte, q2)
    rng = np.random.default_rng(seed)
    for i in rng.choice(len(Xte), size=min(a.n_check, len(Xte)), replace=False):
        for q, (A, H, O) in ((q1, forward_np(Xte[i:i + 1], q1)), (q2, forward_np(Xte[i:i + 1], q2))):
            pa, ph, po = forward_py(Xte[i], q)
            if pa != A[0].tolist() or ph != H[0].tolist() or po != O[0].tolist():
                raise SystemExit(f"Python golden != numpy at block {i}")
    p1 = decide(o1, q1["classes"])
    p2 = decide(o2, q2["classes"])
    rows = pd.DataFrame(Xte, columns=XNAMES)
    rows.insert(0, "block_key", keys)
    for j in range(acc1.shape[1]):
        rows[f"p1_acc{j}"], rows[f"p1_h{j}"] = acc1[:, j], h1[:, j]
    rows["p1_o0"], rows["p1_pred"] = o1[:, 0], p1
    for j in range(acc2.shape[1]):
        rows[f"p2_acc{j}"], rows[f"p2_h{j}"] = acc2[:, j], h2[:, j]
    for k in range(o2.shape[1]):
        rows[f"p2_o{k}"] = o2[:, k]
    rows["p2_pred"] = p2
    rows["final"] = np.where(p1 == 1, p2, -1)
    rows.to_csv(os.path.join(out, f"vectors_seed{seed}.csv"), index=False)

    def doc(q, name):
        b1, b2 = acc_bits(q, xmax)
        return {"name": name, "wbits": q["wbits"], "abits": q["abits"], "inputs": XNAMES,
                "c_offset_per_input": q["c"].tolist(),
                "e_per_input": q["e"], "E": q["E"], "W1q": q["W1q"].tolist(), "b1q": q["b1q"].tolist(),
                "relu_shift_sh": q["sh"], "W2q": q["W2q"].tolist(), "e2": q["e2"], "b2q": q["b2q"].tolist(),
                "classes": np.asarray(q["classes"]).tolist(),
                "acc1_bits_worst_case": b1, "acc2_bits_worst_case": b2,
                "acc1_bits_observed": int(np.abs(acc1 if name == "pass1" else acc2).max()).bit_length() + 1}
    d = {"seed": seed, "lod_fb": a.fb, "formula": FORMULA,
         "pass1": doc(q1, "pass1"), "pass2": doc(q2, "pass2"), "n_vectors": int(len(Xte))}
    with open(os.path.join(out, f"mlp_q_seed{seed}.json"), "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1)
    return d["pass1"]["acc1_bits_worst_case"], d["pass2"]["acc1_bits_worst_case"], \
        d["pass1"]["acc2_bits_worst_case"], d["pass2"]["acc2_bits_worst_case"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features-csv", default=os.path.join("outputs", "block_features_ext.csv"))
    p.add_argument("--int-csv", default=os.path.join("outputs", "task4b", "hw_features_int.csv"))
    p.add_argument("--out-dir", default=os.path.join("outputs", "task4c"))
    p.add_argument("--fb", type=int, default=4)
    p.add_argument("--hidden", type=int, default=16)
    p.add_argument("--alpha", type=float, default=1e-2)
    p.add_argument("--mlp-iter", type=int, default=300)
    p.add_argument("--wbits", type=int, nargs="+", default=[4, 6, 8, 10, 12])
    p.add_argument("--abits", type=int, nargs="+", default=[6, 8, 10])
    p.add_argument("--act-pct", type=float, default=99.99, help="hidden activation percentile on the training set, sets sh")
    p.add_argument("--export-wbits", type=int, default=8)
    p.add_argument("--export-abits", type=int, default=8)
    p.add_argument("--n-check", type=int, default=200, help="blocks used to cross-check Python and numpy golden")
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--n-seeds", type=int, default=5)
    a = p.parse_args()
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    gold = os.path.join(a.out_dir, "golden")
    os.makedirs(gold, exist_ok=True)

    df = pd.read_csv(a.features_csv).merge(pd.read_csv(a.int_csv), on=["image_id", "block_idx"], how="inner")
    df = df.reset_index(drop=True)
    X = build_x(df, a.fb)
    xmax = x_spec_max(a.fb)
    over = [XNAMES[i] for i in range(16) if np.abs(X[:, i]).max() > int(xmax[i])]
    if over:
        raise SystemExit(f"Input exceeds the specification: {over}")
    key = (df["image_id"] + "#" + df["block_idx"].astype(str)).values
    yb, yc = df["binary_label"].values, df["class_id"].values
    img_cls = df["image_id"].str.rsplit("_", n=1).str[0].values
    print(f"{len(df)} blocks | MLP{a.hidden}, LOD FB={a.fb}, alpha={a.alpha} | sweep W{a.wbits} x A{a.abits}")

    rows, out_csv = [], os.path.join(a.out_dir, "quant_results.csv")
    for seed in range(a.n_seeds):
        t0 = time.time()
        trd, ted = split_by_image(df, a.test_size, seed)
        kt = trd["image_id"] + "#" + trd["block_idx"].astype(str)
        ke = ted["image_id"] + "#" + ted["block_idx"].astype(str)
        tr, te = np.where(np.isin(key, kt))[0], np.where(np.isin(key, ke))[0]
        ptr = yb[tr] == 1
        f1m = fold(train_mlp(X[tr], yb[tr], a.hidden, a.alpha, seed, a.mlp_iter))
        f2m = fold(train_mlp(X[tr][ptr], yc[tr][ptr], a.hidden, a.alpha, seed, a.mlp_iter))
        args = (X[te], yb[te], yc[te], img_cls[te])
        rows.append({"seed": seed, "wbits": 0, "abits": 0, "cfg": "float",
                     **eval_float(f1m, f2m, X[te].astype(float), *args[1:])})
        for center in (True, False):
          for wb in a.wbits:
            for ab in a.abits:
                q1 = quantize(f1m, X[tr], wb, ab, a.act_pct, center)
                q2 = quantize(f2m, X[tr][ptr], wb, ab, a.act_pct, center)
                cfg = f"W{wb}A{ab}" + ("" if center else "-nc")
                r = {"seed": seed, "wbits": wb, "abits": ab, "cfg": cfg, **eval_q(q1, q2, *args)}
                if center and wb == a.export_wbits and ab == a.export_abits:
                    r["acc1_p1"], r["acc1_p2"], r["acc2_p1"], r["acc2_p2"] = export(q1, q2, X[te], key[te], seed, a,
                                                                                    xmax, gold)
                rows.append(r)
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        fl = next(r for r in rows if r["seed"] == seed and r["cfg"] == "float")
        ex = next(r for r in rows if r["seed"] == seed and r["cfg"] == f"W{a.export_wbits}A{a.export_abits}")
        print(f"seed {seed} | float e2e={fl['e2e_acc']:.3f} | W{a.export_wbits}A{a.export_abits} "
              f"e2e={ex['e2e_acc']:.3f} | {time.time() - t0:.0f}s")

    res = pd.DataFrame(rows)
    print(f"\nSaved: {out_csv}\nGolden: {gold}")
    base = res[res["cfg"] == "float"].set_index("seed")[METRICS]
    print(f"\nQUANTIZE MLP{a.hidden} 2-pass | mean over seeds, paired Δ against float")
    print(f"{'cfg':<9}{'e2e':>8}{'Δ e2e':>16}{'Δ p1_f1':>16}{'Δ p1_auc':>16}{'Δ p2_f1m':>16}{'Δ fn_incl':>16}")
    print(f"{'float':<8}{base['e2e_acc'].mean():>8.3f}   (-nc = no constant subtraction, the mean goes into the bias)")
    for cfg in [f"W{w}A{b}{m}" for m in ("", "-nc") for w in a.wbits for b in a.abits]:
        c = res[res["cfg"] == cfg].set_index("seed")[METRICS]
        d = c - base
        print(f"{cfg:<9}{c['e2e_acc'].mean():>8.3f}" + "".join(
            f"{d[m].mean():>+9.3f}±{d[m].std():<6.3f}" for m in ["e2e_acc", "p1_f1", "p1_auc", "p2_f1macro", "fn_inclusion"]))
    ex = res[res["cfg"] == f"W{a.export_wbits}A{a.export_abits}"]
    if "acc1_p1" in ex:
        print(f"\nAccumulator width (worst case by specification, max over seeds) for W{a.export_wbits}A{a.export_abits}: "
              f"layer 1 P1={int(ex['acc1_p1'].max())} P2={int(ex['acc1_p2'].max())} bit | "
              f"layer 2 P1={int(ex['acc2_p1'].max())} P2={int(ex['acc2_p2'].max())} bit")
        print(f"Python golden == numpy int64 on {a.n_check} blocks/seed: OK")


if __name__ == "__main__":
    main()
