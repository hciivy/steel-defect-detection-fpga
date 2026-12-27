import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from task3_baseline_svm_rf import split_by_image

HW16 = (["mean", "var", "m3", "m4"] + [f"lbp_bin{i}" for i in range(10)] + ["grad_dx", "grad_dy"])
# must match task4_ridge_mlp.py
LOG_COLS = ["var", "m3", "m4", "grad_dx", "grad_dy"]
METRICS = ["p1_f1", "p1_auc", "p2_f1macro", "e2e_acc", "fn_inclusion", "fn_rolled"]
D = len(HW16)

# (name, reference row, change)
CHAIN = [
    ("F18 + RF", None, "software reference"),
    ("HW16 + RF", "F18 + RF", "new features"),
    ("HW16 ridge 1-pass", "HW16 + RF", "RF -> ridge RTL"),
    ("HW16 ridge 2-pass", "HW16 ridge 1-pass", "1-pass -> 2-pass"),
    ("HW16 MLP16", "HW16 ridge 2-pass", "ridge -> MLP16"),
    ("HW16L ridge 1-pass", "HW16 ridge 1-pass", "+ log2"),
    ("HW16L ridge 2-pass", "HW16 ridge 2-pass", "+ log2"),
    ("HW16L MLP8", "HW16 MLP16", "+ log2, H=8"),
    ("HW16L MLP16", "HW16 MLP16", "+ log2"),
    ("HW16L MLP32", "HW16 MLP16", "+ log2, H=32"),
]
CEIL, RTL = "HW16 + RF", "HW16 ridge 1-pass"


def to_log(df):
    df = df.copy()
    for c in LOG_COLS:
        df[c] = np.sign(df[c]) * np.log2(1.0 + np.abs(df[c]))
    return df


# one 7 class ridge, class -1 is no defect
def ridge_1pass(train, test, seed, a):
    Xtr, Xte = train[HW16].values, test[HW16].values
    y7tr, y7te = train["class_id"].values, test["class_id"].values
    ybte = test["binary_label"].values
    img_cls = test["image_id"].str.rsplit("_", n=1).str[0].values

    est = Pipeline([("sc", StandardScaler()), ("clf", RidgeClassifier(class_weight="balanced"))])
    cv = StratifiedGroupKFold(n_splits=a.cv_folds, shuffle=True, random_state=seed)
    gs = GridSearchCV(est, {"clf__alpha": a.ridge_alphas}, scoring="f1_macro", cv=cv,
                      n_jobs=a.n_jobs, refit=True)
    gs.fit(Xtr, y7tr, groups=train["image_id"].values)
    m = gs.best_estimator_
    classes = m.named_steps["clf"].classes_
    none = int(np.where(classes == -1)[0][0])
    dcols = [i for i in range(len(classes)) if i != none]

    dec = m.decision_function(Xte)
    pred7 = classes[dec.argmax(1)]
    pbin = (pred7 != -1).astype(int)
    score = dec[:, dcols].max(1) - dec[:, none]
    pos = ybte == 1
    p2 = classes[dcols][dec[pos][:, dcols].argmax(1)]

    def fn_rate(cls):
        mk = pos & (img_cls == cls)
        return float((pbin[mk] == 0).mean()) if mk.any() else np.nan

    row = {
        "p1_f1": f1_score(ybte, pbin), "p1_auc": roc_auc_score(ybte, score),
        "p2_f1macro": f1_score(y7te[pos], p2, average="macro"),
        "e2e_acc": float((pred7 == y7te).mean()),
        "fn_inclusion": fn_rate("inclusion"), "fn_rolled": fn_rate("rolled-in_scale"),
        "alpha": gs.best_params_["clf__alpha"],
    }
    return row, m, Xte


def export_ridge1p(m, Xcheck, path, log_feats, seed):
    sc, clf = m.named_steps["sc"], m.named_steps["clf"]
    W = np.asarray(clf.coef_).T
    b = np.asarray(clf.intercept_, dtype=float)
    Wf, bf = W / sc.scale_[:, None], b - (sc.mean_ / sc.scale_) @ W
    err = float(np.abs(Xcheck @ Wf + bf - m.decision_function(Xcheck)).max())
    doc = {
        "model": "ridge_1pass", "seed": seed, "features": HW16,
        "feature_transform": ("sign(x)*log2(1+|x|) for " + ",".join(LOG_COLS)) if log_feats else "none",
        "classes": clf.classes_.tolist(), "note": "class -1 = no defect, decision = argmax(x @ W' + b')",
        "scaler_mean": sc.mean_.tolist(), "scaler_scale": sc.scale_.tolist(),
        "W_standardized": W.tolist(), "b_standardized": b.tolist(),
        "W_folded": Wf.tolist(), "b_folded": bf.tolist(),
        "fold_check_max_abs_err": err,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1)
    return err


def run_ridge1p(df, a):
    w_dir = os.path.join(a.out_dir, "weights")
    os.makedirs(w_dir, exist_ok=True)
    rows = []
    for log_feats in (False, True):
        d = to_log(df) if log_feats else df
        tag = "HW16L" if log_feats else "HW16"
        for seed in range(a.n_seeds):
            train, test = split_by_image(d, a.test_size, seed)
            r, m, Xte = ridge_1pass(train, test, seed, a)
            r["fold_err"] = export_ridge1p(m, Xte, os.path.join(w_dir, f"ridge1p_{tag}_seed{seed}.json"),
                                           log_feats, seed)
            rows.append({"name": f"{tag} ridge 1-pass", "seed": seed, **r})
            print(f"seed {seed} | {tag:<5} ridge 1-pass | alpha={r['alpha']:<6g} p1_f1={r['p1_f1']:.3f} "
                  f"auc={r['p1_auc']:.3f} p2={r['p2_f1macro']:.3f} e2e={r['e2e_acc']:.3f}")
    return pd.DataFrame(rows)


def read_csv(path, what):
    if os.path.exists(path):
        return pd.read_csv(path)
    print(f"[warning] {path} not found, skipping {what}")
    return None


def pick(df, name, **flt):
    if df is None:
        return None
    m = np.ones(len(df), bool)
    for k, v in flt.items():
        m &= (df[k] == v).values
    sub = df[m]
    if sub.empty:
        print(f"[warning] no row {flt} for '{name}'")
        return None
    return sub.set_index("seed")[METRICS]


def collect(a, r1p):
    abl = read_csv(a.ablation_csv, "F18 + RF")
    t4 = read_csv(a.task4_csv, "the HW16 rows of Task 4")
    t4l = read_csv(a.task4_log_csv, "the HW16L 2-pass rows")
    runs = {
        "F18 + RF": pick(abl, "F18 + RF", model="rf", set="F18 (baseline)"),
        "HW16 + RF": pick(t4, "HW16 + RF", model="rf"),
        "HW16 ridge 2-pass": pick(t4, "ridge", model="ridge"),
        "HW16 MLP16": pick(t4, "mlp16", model="mlp16"),
        "HW16L ridge 2-pass": pick(t4l, "ridge log", model="ridge"),
        "HW16L MLP8": pick(t4l, "mlp8 log", model="mlp8"),
        "HW16L MLP16": pick(t4l, "mlp16 log", model="mlp16"),
        "HW16L MLP32": pick(t4l, "mlp32 log", model="mlp32"),
    }
    for nm in ("HW16 ridge 1-pass", "HW16L ridge 1-pass"):
        runs[nm] = r1p[r1p["name"] == nm].set_index("seed")[METRICS]

    abl_hw = pick(abl, "RF HW16 ablation", model="rf", set="B + m3,m4") if abl is not None else None
    if abl_hw is not None and runs["HW16 + RF"] is not None:
        s = abl_hw.index.intersection(runs["HW16 + RF"].index)
        d = abl_hw.loc[s, "e2e_acc"] - runs["HW16 + RF"].loc[s, "e2e_acc"]
        # RF samples features by column index, so column order shifts results slightly
        ok = float(d.abs().max()) < a.rf_tol and abs(float(d.mean())) < a.rf_tol / 2
        print(f"RF HW16 check, ablation vs Task 4 (different column order): max |Δ e2e| = {d.abs().max():.4f}, "
              f"mean Δ = {d.mean():+.4f} -> {'OK (column order noise)' if ok else 'LARGE GAP, check the split and configuration'}")
    if runs["HW16 + RF"] is None and abl_hw is not None:
        runs["HW16 + RF"] = abl_hw
    return {k: v for k, v in runs.items() if v is not None}


def delta(runs, cur, ref):
    if ref not in runs:
        return None
    s = runs[cur].index.intersection(runs[ref].index)
    return runs[cur].loc[s] - runs[ref].loc[s]


def fmt(x, sign=False):
    return f"{x.mean():{'+' if sign else ''}.3f}±{x.std():.3f}"


def report(runs):
    names = [n for n, _, _ in CHAIN if n in runs]
    W = 20
    print("\nRESULT CHAIN (mean ± std over seeds)")
    print(f"{'row':<{W}}{'n':>3}" + "".join(f"{m:>15}" for m in METRICS))
    for n in names:
        r = runs[n]
        print(f"{n:<{W}}{len(r):>3}" + "".join(f"{fmt(r[m]):>15}" for m in METRICS))

    show = ["e2e_acc", "p1_f1", "fn_inclusion", "fn_rolled"]
    for title, ref_of in [
        (f"Δ against the reference step (column 'change')", lambda n: dict((c, r) for c, r, _ in CHAIN)[n]),
        (f"Δ against the ceiling {CEIL}", lambda n: CEIL if n != CEIL else None),
        (f"Δ against the old RTL ({RTL})", lambda n: RTL if n != RTL else None),
    ]:
        print(f"\n{title} | paired by seed")
        print(f"{'row':<{W}}{'change':<18}" + "".join(f"{m:>15}" for m in show))
        for n in names:
            ref = ref_of(n)
            d = delta(runs, n, ref) if ref else None
            note = dict((c, t) for c, _, t in CHAIN)[n] if "step" in title else ""
            if d is None or d.empty:
                continue
            print(f"{n:<{W}}{note[:17]:<18}" + "".join(f"{fmt(d[m], True):>15}" for m in show))

    print("\nCost / block (scaler folded in): ridge 1-pass 112 MAC, 119 parameters, "
          "ridge 2-pass 16+96 MAC, MLP16 2-pass 272+352 MAC.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features-csv", default=os.path.join("outputs", "block_features_ext.csv"))
    p.add_argument("--ablation-csv", default=os.path.join("outputs", "ablation_results.csv"))
    p.add_argument("--task4-csv", default=os.path.join("outputs", "task4", "task4_results.csv"))
    p.add_argument("--task4-log-csv", default=os.path.join("outputs", "task4_log", "task4_results.csv"))
    p.add_argument("--out-dir", default=os.path.join("outputs", "task4_summary"))
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--n-seeds", type=int, default=5)
    p.add_argument("--cv-folds", type=int, default=3)
    p.add_argument("--ridge-alphas", type=float, nargs="+", default=[1e-2, 1e-1, 1, 10, 100, 1000])
    p.add_argument("--rf-tol", type=float, default=0.01, help="|Δ e2e| tolerance for the RF check, ablation vs Task 4")
    p.add_argument("--n-jobs", type=int, default=-1)
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    df = pd.read_csv(a.features_csv)
    r1p = run_ridge1p(df, a)
    r1p.to_csv(os.path.join(a.out_dir, "ridge1p_results.csv"), index=False)
    print(f"Ridge 1-pass scaler folding check: max |err| = {r1p['fold_err'].max():.2e}")

    runs = collect(a, r1p)
    long = pd.concat([v.assign(name=k).reset_index() for k, v in runs.items()], ignore_index=True)
    out = os.path.join(a.out_dir, "chain_results.csv")
    long.to_csv(out, index=False)
    print(f"Saved: {out}")
    report(runs)


if __name__ == "__main__":
    main()
