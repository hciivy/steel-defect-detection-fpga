import argparse
import json
import os
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight

from task3_baseline_svm_rf import CLASS_NAMES, split_by_image

HW16 = (["mean", "var", "m3", "m4"] + [f"lbp_bin{i}" for i in range(10)] + ["grad_dx", "grad_dy"])
LOG_COLS = ["var", "m3", "m4", "grad_dx", "grad_dy"]
METRICS = ["p1_f1", "p1_auc", "p2_f1macro", "e2e_acc", "fn_inclusion", "fn_rolled"]
D = len(HW16)
K = len(CLASS_NAMES)


def load_data(path, log_feats):
    df = pd.read_csv(path)
    miss = [c for c in HW16 + ["image_id", "binary_label", "class_id"] if c not in df.columns]
    if miss:
        raise SystemExit(f"Missing columns in {path}: {miss}")
    if log_feats:  # log2 dynamic range compression
        for c in LOG_COLS:
            df[c] = np.sign(df[c]) * np.log2(1.0 + np.abs(df[c]))
    return df


# returns the model, parameter grid, step taking sample_weight
def build(kind, seed, a):
    if kind == "rf":
        return RandomForestClassifier(n_estimators=a.rf_trees, class_weight="balanced",
                                      n_jobs=a.n_jobs, random_state=0), None, None
    if kind == "svm":
        est = Pipeline([("sc", StandardScaler()),
                        ("svm", SVC(kernel="rbf", C=a.svm_c, gamma="scale", class_weight="balanced"))])
        grid = {"svm__C": a.svm_c_grid} if a.svm_cv else None
        return est, grid, None
    if kind == "ridge":
        est = Pipeline([("sc", StandardScaler()), ("clf", RidgeClassifier(class_weight="balanced"))])
        return est, {"clf__alpha": a.ridge_alphas}, None
    if kind.startswith("mlp"):
        h = int(kind[3:])
        est = Pipeline([("sc", StandardScaler()),
                        ("clf", MLPClassifier(hidden_layer_sizes=(h,), activation="relu", solver="adam",
                                              learning_rate_init=1e-3, batch_size=256,
                                              max_iter=a.mlp_iter, n_iter_no_change=10, tol=1e-4,
                                              random_state=seed))])
        return est, {"clf__alpha": a.mlp_alphas}, "clf"
    raise ValueError(kind)


def fit_select(kind, X, y, groups, scoring, seed, a):
    est, grid, sw_step = build(kind, seed, a)
    fit_kw = {}
    if sw_step:
        fit_kw[f"{sw_step}__sample_weight"] = compute_sample_weight("balanced", y)
    if grid is None:
        return est.fit(X, y, **fit_kw), {}
    cv = StratifiedGroupKFold(n_splits=a.cv_folds, shuffle=True, random_state=seed)
    gs = GridSearchCV(est, grid, scoring=scoring, cv=cv, n_jobs=a.n_jobs, refit=True)
    gs.fit(X, y, groups=groups, **fit_kw)
    return gs.best_estimator_, gs.best_params_


def score_p1(model, X):
    if hasattr(model, "decision_function") and not isinstance(model, RandomForestClassifier):
        try:
            return model.decision_function(X)
        except AttributeError:
            pass
    return model.predict_proba(X)[:, 1]


# (parameters, MACs, note) per block
def hw_cost(kind, model, X, n_out):
    if kind == "ridge":
        return n_out * (D + 1), n_out * D, "-"
    if kind.startswith("mlp"):
        h = int(kind[3:])
        return h * (D + 1) + n_out * (h + 1), h * (D + n_out), f"{h} ReLU"
    if kind == "svm":
        svc = model.named_steps["svm"]
        nsv = int(svc.n_support_.sum())
        if n_out == 1:
            return nsv * (D + 1) + 1, nsv * (D + 1), f"{nsv} exp"
        n_pairs = K * (K - 1) // 2
        return nsv * (D + K - 1) + n_pairs, nsv * (D + K - 1), f"{nsv} exp"
    if kind == "rf":
        nodes = sum(t.tree_.node_count for t in model.estimators_)
        visited = np.asarray(model.decision_path(X)[0].sum(axis=1)).ravel()
        cmp = float((visited - len(model.estimators_)).mean())
        return nodes, 0, f"{cmp:.0f} cmp"
    raise ValueError(kind)


def linear_layers(kind, model):
    clf = model.named_steps["clf"]
    if kind == "ridge":
        W = np.asarray(clf.coef_).reshape(-1, D).T
        return [(W.copy(), np.atleast_1d(clf.intercept_).astype(float).copy())]
    return [(W.copy(), b.copy()) for W, b in zip(clf.coefs_, clf.intercepts_)]


def forward(layers, X):
    h = X
    for i, (W, b) in enumerate(layers):
        h = h @ W + b
        if i < len(layers) - 1:
            h = np.maximum(h, 0.0)
    return h


def export_pass(kind, model, Xcheck):
    sc = model.named_steps["sc"]
    mu, s = sc.mean_, sc.scale_
    layers = linear_layers(kind, model)
    # fold the scaler into the first layer: W' = W / s, b' = b - (mu / s) W
    W0, b0 = layers[0]
    folded = [(W0 / s[:, None], b0 - (mu / s) @ W0)] + layers[1:]

    out_fold = forward(folded, Xcheck)
    if kind == "ridge":
        ref = model.decision_function(Xcheck).reshape(len(Xcheck), -1)
    else:
        ref = forward(layers, sc.transform(Xcheck))
    err = float(np.max(np.abs(out_fold - ref)))
    pred_fold = (out_fold[:, 0] > 0).astype(int) if out_fold.shape[1] == 1 else out_fold.argmax(1)
    pred_ref = model.predict(Xcheck)
    classes = model.named_steps["clf"].classes_
    agree = float((classes[pred_fold] == pred_ref).mean())

    L = lambda ls: [{"W": W.tolist(), "b": b.tolist()} for W, b in ls]
    return {
        "scaler_mean": mu.tolist(), "scaler_scale": s.tolist(),
        "layers_standardized": L(layers),
        "layers_folded": L(folded),
        "classes": classes.tolist(),
        "fold_check": {"max_abs_err_output": err, "pred_agreement": agree, "n": int(len(Xcheck))},
    }


def export_model(kind, seed, p1, p2, Xte, Xte_pos, a, out_dir):
    hid = "linear (no hidden layer)" if kind == "ridge" else "ReLU after every layer except the last"
    doc = {
        "model": kind, "seed": seed, "features": HW16,
        "feature_transform": ("sign(x)*log2(1+|x|) for " + ",".join(LOG_COLS)) if a.log_feats else "none",
        "class_names_by_class_id": CLASS_NAMES,
        "convention": "y = x @ W + b, W shape (in, out); " + hid,
        "folding": "layers_folded applies to raw x: W' = W / s[:,None], b' = b - (mu/s) @ W",
        "pass1_decision": "output[0] > 0 -> defect (MLP: logit, same as prob > 0.5)",
        "pass2_decision": "argmax(output) -> classes[argmax]",
        "pass1": export_pass(kind, p1, Xte),
        "pass2": export_pass(kind, p2, Xte_pos),
    }
    path = os.path.join(out_dir, f"{kind}_seed{seed}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1)
    return doc["pass1"]["fold_check"], doc["pass2"]["fold_check"]


def run_one(kind, train, test, seed, a, w_dir):
    Xtr, Xte = train[HW16].values, test[HW16].values
    ybtr, ybte = train["binary_label"].values, test["binary_label"].values
    yc_tr, yc_te = train["class_id"].values, test["class_id"].values
    g_tr = train["image_id"].values
    img_cls = test["image_id"].str.rsplit("_", n=1).str[0].values

    p1, hp1 = fit_select(kind, Xtr, ybtr, g_tr, "f1", seed, a)
    pred = p1.predict(Xte)
    score = score_p1(p1, Xte)

    ptr, pte = ybtr == 1, ybte == 1
    p2, hp2 = fit_select(kind, Xtr[ptr], yc_tr[ptr], g_tr[ptr], "f1_macro", seed, a)
    p2_f1 = f1_score(yc_te[pte], p2.predict(Xte[pte]), average="macro")

    pred_cls = np.full(len(test), -1)
    m = pred == 1
    if m.any():
        pred_cls[m] = p2.predict(Xte[m])
    correct = np.where(ybte == 0, pred == 0, (pred == 1) & (pred_cls == yc_te))

    def fn_rate(cls):
        mk = pte & (img_cls == cls)
        return float((pred[mk] == 0).mean()) if mk.any() else np.nan

    c1 = hw_cost(kind, p1, Xte, 1)
    c2 = hw_cost(kind, p2, Xte[pte], K)
    row = {
        "seed": seed, "model": kind,
        "p1_f1": f1_score(ybte, pred), "p1_auc": roc_auc_score(ybte, score),
        "p2_f1macro": p2_f1, "e2e_acc": float(correct.mean()),
        "fn_inclusion": fn_rate("inclusion"), "fn_rolled": fn_rate("rolled-in_scale"),
        "p1_params": c1[0], "p1_mac": c1[1], "p1_other": c1[2],
        "p2_params": c2[0], "p2_mac": c2[1], "p2_other": c2[2],
        "p1_hp": json.dumps(hp1), "p2_hp": json.dumps(hp2),
    }
    if kind == "ridge" or kind.startswith("mlp"):
        f1c, f2c = export_model(kind, seed, p1, p2, Xte, Xte[pte], a, w_dir)
        row["fold_err_p1"], row["fold_err_p2"] = f1c["max_abs_err_output"], f2c["max_abs_err_output"]
        row["fold_agree"] = min(f1c["pred_agreement"], f2c["pred_agreement"])
    return row


def summarize(res, kinds, ref="rf"):
    print("\nSUMMARY (HW16)")
    print(f"mean ± std over {res['seed'].nunique()} seeds | Δ: paired by seed against {ref.upper()}")
    print(f"{'model':<8}" + "".join(f"{m:>17}" for m in METRICS))
    base = res[res["model"] == ref].set_index("seed") if ref in kinds else None
    for k in kinds:
        cur = res[res["model"] == k].set_index("seed")
        print(f"{k:<8}" + "".join(f"{cur[m].mean():>9.3f}±{cur[m].std():<7.3f}" for m in METRICS))
        if base is not None and k != ref:
            d = (cur[METRICS] - base.loc[cur.index, METRICS])
            print(f"{'  Δ':<8}" + "".join(f"{d[m].mean():>+9.3f}±{d[m].std():<7.3f}" for m in METRICS))

    print("\nHardware cost / block (scaler folded in, SVM/RF averaged over seeds)")
    print(f"{'model':<8}{'P1 params':>11}{'P1 MAC':>9}{'P1 other':>13}{'P2 params':>11}{'P2 MAC':>9}{'P2 other':>13}")
    for k in kinds:
        cur = res[res["model"] == k]
        o1, o2 = cur["p1_other"].iloc[0], cur["p2_other"].iloc[0]
        if k in ("svm", "rf"):
            avg = lambda s: f"~{np.mean([float(v.split()[0]) for v in s]):.0f} {s.iloc[0].split()[1]}"
            o1, o2 = avg(cur["p1_other"]), avg(cur["p2_other"])
        print(f"{k:<8}{cur['p1_params'].mean():>11.0f}{cur['p1_mac'].mean():>9.0f}{o1:>13}"
              f"{cur['p2_params'].mean():>11.0f}{cur['p2_mac'].mean():>9.0f}{o2:>13}")

    print("\nHyperparameters chosen by CV (per seed)")
    for k in kinds:
        cur = res[res["model"] == k]
        if cur["p1_hp"].iloc[0] == "{}":
            continue
        print(f"  {k:<7} P1: {list(cur['p1_hp'])}\n  {'':<7} P2: {list(cur['p2_hp'])}")

    if "fold_agree" in res.columns:
        f = res.dropna(subset=["fold_agree"])
        print(f"\nScaler folding check: max |err| output P1={f['fold_err_p1'].max():.2e}, "
              f"P2={f['fold_err_p2'].max():.2e}, min prediction agreement={f['fold_agree'].min():.4f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features-csv", default=os.path.join("outputs", "block_features_ext.csv"))
    p.add_argument("--out-dir", default=os.path.join("outputs", "task4"))
    p.add_argument("--models", nargs="+", default=["rf", "svm", "ridge", "mlp"],
                   help="rf svm ridge mlp (mlp = every H in --mlp-hidden)")
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--n-seeds", type=int, default=5)
    p.add_argument("--cv-folds", type=int, default=3)
    p.add_argument("--rf-trees", type=int, default=300)
    p.add_argument("--svm-c", type=float, default=10.0)
    p.add_argument("--svm-cv", action="store_true", help="choose C by CV instead of a fixed value")
    p.add_argument("--svm-c-grid", type=float, nargs="+", default=[1.0, 10.0, 100.0])
    p.add_argument("--ridge-alphas", type=float, nargs="+", default=[1e-2, 1e-1, 1, 10, 100, 1000])
    p.add_argument("--mlp-hidden", type=int, nargs="+", default=[8, 16, 32])
    p.add_argument("--mlp-alphas", type=float, nargs="+", default=[1e-4, 1e-3, 1e-2, 1e-1])
    p.add_argument("--mlp-iter", type=int, default=300)
    p.add_argument("--log-feats", action="store_true",
                   help="compress var,m3,m4,grad with sign*log2(1+|x|) (off by default)")
    p.add_argument("--n-jobs", type=int, default=-1)
    a = p.parse_args()

    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    w_dir = os.path.join(a.out_dir, "weights")
    os.makedirs(w_dir, exist_ok=True)

    kinds = []
    for k in a.models:
        kinds += [f"mlp{h}" for h in a.mlp_hidden] if k == "mlp" else [k]

    df = load_data(a.features_csv, a.log_feats)
    print(f"{len(df)} blocks, {df['image_id'].nunique()} images, positive {df['binary_label'].mean():.1%}, "
          f"model: {kinds}, log_feats={a.log_feats}")

    rows = []
    out_csv = os.path.join(a.out_dir, "task4_results.csv")
    for seed in range(a.n_seeds):
        train, test = split_by_image(df, a.test_size, seed)
        for k in kinds:
            t0 = time.time()
            r = run_one(k, train, test, seed, a, w_dir)
            rows.append(r)
            pd.DataFrame(rows).to_csv(out_csv, index=False)  # save after every model
            print(f"seed {seed} | {k:<6} | p1_f1={r['p1_f1']:.3f} auc={r['p1_auc']:.3f} "
                  f"p2={r['p2_f1macro']:.3f} e2e={r['e2e_acc']:.3f} | {time.time() - t0:.0f}s")

    res = pd.DataFrame(rows)
    print(f"\nSaved: {out_csv}\nWeights JSON: {w_dir}")
    summarize(res, kinds)


if __name__ == "__main__":
    main()
