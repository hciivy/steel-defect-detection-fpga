import argparse
import os

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from task3_baseline_svm_rf import FEATURE_NAMES, crop_blocks, index_images, split_by_image

STATS = ["mean", "std", "skew", "kurtosis"]
LBP = [f for f in FEATURE_NAMES if f.startswith("lbp_")]
GRAD = ["grad_dx", "grad_dy"]

# (name, columns, reference row)
FEATURE_SETS = [
    ("F18 (baseline)", FEATURE_NAMES, None),
    ("- GLCM", STATS + LBP, "F18 (baseline)"),
    ("- skew/kurt", ["mean", "std"] + LBP, "- GLCM"),
    ("std -> var", ["mean", "var"] + LBP, "- skew/kurt"),
    ("+ grad = B", ["mean", "var"] + LBP + GRAD, "std -> var"),
    ("F18 + grad", FEATURE_NAMES + GRAD, "F18 (baseline)"),
    ("F18 - skew/kurt", [f for f in FEATURE_NAMES if f not in ("skew", "kurtosis")], "F18 (baseline)"),
    ("B + m3,m4", ["mean", "var"] + LBP + GRAD + ["m3", "m4"], "+ grad = B"),
    ("B + s3,s4", ["mean", "var"] + LBP + GRAD + ["s3", "s4"], "+ grad = B"),
]
EXT_COLS = ["grad_dx", "grad_dy", "m3", "m4", "s3", "s4"]
METRICS = ["p1_f1", "p1_auc", "p2_f1macro", "e2e_acc", "fn_inclusion", "fn_rolled"]


# gradients, central moments m3 m4, power sums s3 s4
def add_ext_features(df, img_dir, grid_dim, cache):
    if os.path.exists(cache):
        cached = pd.read_csv(cache)
        if all(c in cached.columns for c in EXT_COLS):
            print(f"Reading cache: {cache}")
            return cached
        print("Old cache lacks the new columns, recomputing.")
    print("Computing extended features (runs once)...")
    paths = index_images(img_dir)
    recs = []
    for iid in df["image_id"].unique():
        if iid not in paths:
            continue
        img = np.array(Image.open(paths[iid]).convert("L")).astype(np.int32)  # avoid uint8 overflow
        for idx, blk in crop_blocks(img, grid_dim):
            x = blk.astype(np.float64).ravel()
            d = x - x.mean()
            recs.append({
                "image_id": iid, "block_idx": idx,
                "grad_dx": int(np.abs(np.diff(blk, axis=1)).sum()),
                "grad_dy": int(np.abs(np.diff(blk, axis=0)).sum()),
                "m3": float((d ** 3).mean()), "m4": float((d ** 4).mean()),
                "s3": float((x ** 3).mean()), "s4": float((x ** 4).mean()),
            })
    out = df.merge(pd.DataFrame(recs), on=["image_id", "block_idx"], how="inner")
    out["var"] = out["std"] ** 2
    out.to_csv(cache, index=False)
    print(f"Saved: {cache} ({len(out)} blocks)")
    return out


def make_model(kind, a):
    if kind == "rf":
        return RandomForestClassifier(n_estimators=a.rf_trees, class_weight="balanced",
                                      n_jobs=a.n_jobs, random_state=0)
    return Pipeline([("sc", StandardScaler()),
                     ("svm", SVC(kernel="rbf", C=a.svm_c, gamma="scale", class_weight="balanced"))])


def run_one(train, test, cols, kind, a):
    Xtr, Xte = train[cols].values, test[cols].values
    y_bin, y_cls = test["binary_label"].values, test["class_id"].values
    img_cls = test["image_id"].str.rsplit("_", n=1).str[0].values

    p1 = make_model(kind, a).fit(Xtr, train["binary_label"].values)
    pred = p1.predict(Xte)
    score = p1.predict_proba(Xte)[:, 1] if kind == "rf" else p1.decision_function(Xte)

    pos_tr = train["binary_label"].values == 1
    pos_te = y_bin == 1
    # Pass 2 oracle: true positive blocks only
    p2 = make_model(kind, a).fit(Xtr[pos_tr], train["class_id"].values[pos_tr])
    p2_f1 = f1_score(y_cls[pos_te], p2.predict(Xte[pos_te]), average="macro")

    pred_cls = np.full(len(test), -1)
    m = pred == 1
    if m.any():
        pred_cls[m] = p2.predict(Xte[m])
    correct = np.where(y_bin == 0, pred == 0, (pred == 1) & (pred_cls == y_cls))

    def fn_rate(cls):
        mask = pos_te & (img_cls == cls)
        return float((pred[mask] == 0).mean()) if mask.any() else np.nan

    return {
        "p1_f1": f1_score(y_bin, pred), "p1_auc": roc_auc_score(y_bin, score),
        "p2_f1macro": p2_f1, "e2e_acc": float(correct.mean()),
        "fn_inclusion": fn_rate("inclusion"), "fn_rolled": fn_rate("rolled-in_scale"),
    }


def summarize(res, kind):
    r = res[res["model"] == kind]
    print(f"\n{kind.upper()} ({r['seed'].nunique()} seeds)")
    print("Values: mean ± std over seeds | Delta: against the reference row, paired by seed")
    hdr = f"{'feature set':<16}{'n':>3} " + " ".join(f"{m:>15}" for m in METRICS)
    print(hdr)
    for name, cols, ref in FEATURE_SETS:
        cur = r[r["set"] == name].set_index("seed")
        vals = " ".join(f"{cur[m].mean():>7.3f}±{cur[m].std():<7.3f}" for m in METRICS)
        print(f"{name:<16}{len(cols):>3} {vals}")
        if ref is not None:
            base = r[r["set"] == ref].set_index("seed")
            d = cur[METRICS] - base[METRICS]
            dv = " ".join(f"{d[m].mean():>+7.3f}±{d[m].std():<7.3f}" for m in METRICS)
            print(f"{'  Δ vs ' + ref[:9]:<19} {dv}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--img-dir", required=True)
    p.add_argument("--features-csv", default=os.path.join("outputs", "block_features.csv"))
    p.add_argument("--cache", default=os.path.join("outputs", "block_features_ext.csv"))
    p.add_argument("--out-csv", default=os.path.join("outputs", "ablation_results.csv"))
    p.add_argument("--grid-dim", type=int, default=4)
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--n-seeds", type=int, default=5)
    p.add_argument("--model", choices=["rf", "svm", "both"], default="rf")
    p.add_argument("--rf-trees", type=int, default=300)
    p.add_argument("--svm-c", type=float, default=10.0)
    p.add_argument("--n-jobs", type=int, default=-1)
    a = p.parse_args()

    df = add_ext_features(pd.read_csv(a.features_csv), a.img_dir, a.grid_dim, a.cache)
    kinds = ["rf", "svm"] if a.model == "both" else [a.model]

    rows = []
    for seed in range(a.n_seeds):
        train, test = split_by_image(df, a.test_size, seed)
        for kind in kinds:
            for name, cols, _ in FEATURE_SETS:
                m = run_one(train, test, cols, kind, a)
                rows.append({"seed": seed, "model": kind, "set": name, **m})
                print(f"seed {seed} | {kind} | {name:<16} | p1_f1={m['p1_f1']:.3f} e2e={m['e2e_acc']:.3f}")

    res = pd.DataFrame(rows)
    res.to_csv(a.out_csv, index=False)
    print(f"\nPer seed results saved: {a.out_csv}")
    for kind in kinds:
        summarize(res, kind)


if __name__ == "__main__":
    main()
