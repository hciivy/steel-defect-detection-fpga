import argparse
import json
import os
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import kurtosis, skew
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

LBP_P = 8
LBP_R = 1
GLCM_DISTANCES = [1]
GLCM_ANGLES = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
GLCM_PROPS = ["contrast", "homogeneity", "energy", "correlation"]

FEATURE_NAMES = (
    ["mean", "std", "skew", "kurtosis"]
    + [f"glcm_{p}" for p in GLCM_PROPS]
    + [f"lbp_bin{i}" for i in range(LBP_P + 2)]
)

CLASS_NAMES = [
    "crazing", "inclusion", "patches",
    "pitted_surface", "rolled-in_scale", "scratches",
]

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def index_images(img_dir: str) -> Dict[str, str]:
    mapping = {}
    for root, _, files in os.walk(img_dir):
        for f in files:
            stem, ext = os.path.splitext(f)
            if ext.lower() in IMG_EXTS:
                mapping[stem] = os.path.join(root, f)
    return mapping


# same grid as Task 2
def crop_blocks(img: np.ndarray, grid_dim: int) -> List[Tuple[int, np.ndarray]]:
    h, w = img.shape[:2]
    block_h = h / grid_dim
    block_w = w / grid_dim
    blocks = []
    for r in range(grid_dim):
        for c in range(grid_dim):
            y0, y1 = int(round(r * block_h)), int(round((r + 1) * block_h))
            x0, x1 = int(round(c * block_w)), int(round((c + 1) * block_w))
            idx = r * grid_dim + c
            blocks.append((idx, img[y0:y1, x0:x1]))
    return blocks


# 4 statistics, 4 GLCM, 10 LBP bins
def extract_block_features(block_img: np.ndarray) -> np.ndarray:
    block_img = block_img.astype(np.uint8)
    flat = block_img.flatten().astype(np.float64)

    stats = [
        flat.mean(),
        flat.std(),
        float(skew(flat)) if flat.std() > 0 else 0.0,
        float(kurtosis(flat)) if flat.std() > 0 else 0.0,
    ]

    glcm = graycomatrix(
        block_img, distances=GLCM_DISTANCES, angles=GLCM_ANGLES,
        levels=256, symmetric=True, normed=True,
    )
    glcm_feats = [float(graycoprops(glcm, prop).mean()) for prop in GLCM_PROPS]

    lbp = local_binary_pattern(block_img, P=LBP_P, R=LBP_R, method="uniform")
    n_bins = LBP_P + 2
    hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins), density=True)

    return np.concatenate([stats, glcm_feats, hist]).astype(np.float64)


def build_feature_table(img_dir: str, block_labels_csv: str, grid_dim: int) -> pd.DataFrame:
    df_labels = pd.read_csv(block_labels_csv)
    image_ids = df_labels["image_id"].unique()
    image_path_map = index_images(img_dir)

    rows = []
    missing = []
    for image_id in image_ids:
        path = image_path_map.get(image_id)
        if path is None:
            missing.append(image_id)
            continue
        img = np.array(Image.open(path).convert("L"))
        blocks = crop_blocks(img, grid_dim)
        sub = df_labels[df_labels["image_id"] == image_id].set_index("block_idx")

        for idx, crop in blocks:
            if idx not in sub.index or crop.size == 0:
                continue
            feat = extract_block_features(crop)
            row = {"image_id": image_id, "block_idx": idx}
            row.update(dict(zip(FEATURE_NAMES, feat)))
            row["binary_label"] = int(sub.loc[idx, "binary_label"])
            row["class_label"] = sub.loc[idx, "class_label"]
            row["class_id"] = int(sub.loc[idx, "class_id"])
            rows.append(row)

    if missing:
        print(f"[warning] no image for {len(missing)} image_id, e.g. {missing[:5]}")

    return pd.DataFrame(rows)


def image_level_label(df: pd.DataFrame) -> pd.Series:
    def dominant(g):
        pos = g[g["binary_label"] == 1]
        if len(pos) == 0:
            return "no_defect"
        return pos["class_label"].mode().iat[0]

    return df.groupby("image_id").apply(dominant)


# split by image to avoid leakage between blocks
def split_by_image(df: pd.DataFrame, test_size: float, random_state: int):
    img_labels = image_level_label(df)
    train_ids, test_ids = train_test_split(
        img_labels.index, test_size=test_size, random_state=random_state,
        stratify=img_labels.values,
    )
    train_df = df[df["image_id"].isin(train_ids)].reset_index(drop=True)
    test_df = df[df["image_id"].isin(test_ids)].reset_index(drop=True)
    return train_df, test_df


def train_pass1(X_train, y_train, n_jobs: int = -1):
    svm_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(kernel="rbf", class_weight="balanced", probability=True)),
    ])
    svm_grid = GridSearchCV(
        svm_pipe,
        param_grid={"svm__C": [0.1, 1, 10, 100], "svm__gamma": ["scale", 0.01, 0.001]},
        scoring="f1", cv=5, n_jobs=n_jobs,
    )
    svm_grid.fit(X_train, y_train)

    rf = RandomForestClassifier(class_weight="balanced", random_state=42)
    rf_grid = GridSearchCV(
        rf,
        param_grid={"n_estimators": [100, 300], "max_depth": [None, 10, 20]},
        scoring="f1", cv=5, n_jobs=n_jobs,
    )
    rf_grid.fit(X_train, y_train)

    return {"svm": svm_grid.best_estimator_, "rf": rf_grid.best_estimator_}


def eval_pass1(model, X_test, y_test):
    y_pred = model.predict(X_test)
    result = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }
    if hasattr(model, "predict_proba"):
        y_score = model.predict_proba(X_test)[:, 1]
        result["roc_auc"] = roc_auc_score(y_test, y_score)
    return result, y_pred


def train_pass2(X_train, y_train, n_jobs: int = -1):
    svm_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(kernel="rbf", class_weight="balanced")),
    ])
    svm_grid = GridSearchCV(
        svm_pipe,
        param_grid={"svm__C": [0.1, 1, 10, 100], "svm__gamma": ["scale", 0.01, 0.001]},
        scoring="f1_macro", cv=5, n_jobs=n_jobs,
    )
    svm_grid.fit(X_train, y_train)

    rf = RandomForestClassifier(class_weight="balanced", random_state=42)
    rf_grid = GridSearchCV(
        rf,
        param_grid={"n_estimators": [100, 300], "max_depth": [None, 10, 20]},
        scoring="f1_macro", cv=5, n_jobs=n_jobs,
    )
    rf_grid.fit(X_train, y_train)

    return {"svm": svm_grid.best_estimator_, "rf": rf_grid.best_estimator_}


def eval_pass2(model, X_test, y_test):
    y_pred = model.predict(X_test)
    labels_present = sorted(set(y_test) | set(y_pred))
    target_names = [CLASS_NAMES[i] for i in labels_present]
    report = classification_report(
        y_test, y_pred, labels=labels_present, target_names=target_names,
        output_dict=True, zero_division=0,
    )
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "classification_report": report,
        "confusion_matrix": confusion_matrix(y_test, y_pred, labels=labels_present).tolist(),
        "confusion_matrix_labels": target_names,
    }, y_pred


# chain Pass 1 into Pass 2 without ground truth
def eval_end_to_end(pass1_model, pass2_model, X_test, df_test: pd.DataFrame):
    df_test = df_test.copy()
    df_test["pred_binary"] = pass1_model.predict(X_test)

    pos_mask = df_test["pred_binary"] == 1
    df_test["pred_class_id"] = -1
    if pos_mask.sum() > 0:
        df_test.loc[pos_mask, "pred_class_id"] = pass2_model.predict(X_test[pos_mask.values])

    def block_correct(row):
        true_pos = row["binary_label"] == 1
        pred_pos = row["pred_binary"] == 1
        if not true_pos and not pred_pos:
            return True
        if true_pos and pred_pos:
            return row["pred_class_id"] == row["class_id"]
        return False

    df_test["end_to_end_correct"] = df_test.apply(block_correct, axis=1)

    matched_tp = df_test[(df_test["binary_label"] == 1) & (df_test["pred_binary"] == 1)]
    matched_class_acc = (
        float((matched_tp["pred_class_id"] == matched_tp["class_id"]).mean())
        if len(matched_tp) > 0 else None
    )

    return {
        "end_to_end_block_accuracy": float(df_test["end_to_end_correct"].mean()),
        "pass2_accuracy_on_matched_true_positives": matched_class_acc,
        "n_test_blocks": int(len(df_test)),
        "n_true_positive_blocks": int((df_test["binary_label"] == 1).sum()),
        "n_pass1_predicted_positive": int(pos_mask.sum()),
    }


def main():
    parser = argparse.ArgumentParser(description="Task 3 - SVM / RF baseline")
    parser.add_argument("--img-dir", required=True, help="NEU-DET image folder")
    parser.add_argument("--block-labels-csv", required=True, help="block_labels.csv from Task 2")
    parser.add_argument("--out-dir", default="outputs")
    parser.add_argument("--grid-dim", type=int, default=4)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=-1, help="cores for GridSearchCV")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "models"), exist_ok=True)

    print("Steps 1-3: crop blocks, extract features, join labels")
    df = build_feature_table(args.img_dir, args.block_labels_csv, args.grid_dim)
    print(f"Blocks with features: {len(df)}")
    feat_csv_path = os.path.join(args.out_dir, "block_features.csv")
    df.to_csv(feat_csv_path, index=False)
    print(f"Saved: {feat_csv_path}")

    print("\nStep 4: train / test split by image")
    train_df, test_df = split_by_image(df, args.test_size, args.random_state)
    print(f"Train images: {train_df['image_id'].nunique()} | Test images: {test_df['image_id'].nunique()}")
    print(f"Train blocks: {len(train_df)} | Test blocks: {len(test_df)}")

    X_train = train_df[FEATURE_NAMES].values
    X_test = test_df[FEATURE_NAMES].values
    y_train_bin = train_df["binary_label"].values
    y_test_bin = test_df["binary_label"].values

    print("\nSteps 5-6: train Pass 1 (binary detector)")
    pass1_models = train_pass1(X_train, y_train_bin, args.n_jobs)
    pass1_metrics = {}
    for name, model in pass1_models.items():
        metrics, _ = eval_pass1(model, X_test, y_test_bin)
        pass1_metrics[name] = metrics
        joblib.dump(model, os.path.join(args.out_dir, "models", f"pass1_{name}.joblib"))
        print(f"  Pass1 [{name.upper()}] acc={metrics['accuracy']:.3f} "
              f"f1={metrics['f1']:.3f} recall={metrics['recall']:.3f} "
              f"auc={metrics.get('roc_auc', float('nan')):.3f}")

    print("\nStep 7: train Pass 2 (multi-class, positive blocks only)")
    train_pos = train_df[train_df["binary_label"] == 1]
    test_pos = test_df[test_df["binary_label"] == 1]
    X_train_pos = train_pos[FEATURE_NAMES].values
    X_test_pos = test_pos[FEATURE_NAMES].values
    y_train_cls = train_pos["class_id"].values
    y_test_cls = test_pos["class_id"].values

    pass2_models = train_pass2(X_train_pos, y_train_cls, args.n_jobs)
    pass2_metrics = {}
    for name, model in pass2_models.items():
        metrics, _ = eval_pass2(model, X_test_pos, y_test_cls)
        pass2_metrics[name] = metrics
        joblib.dump(model, os.path.join(args.out_dir, "models", f"pass2_{name}.joblib"))
        print(f"  Pass2 [{name.upper()}] accuracy (oracle, true positive blocks) = {metrics['accuracy']:.3f}")

    print("\nStep 8: end-to-end evaluation (Pass 1 -> Pass 2)")
    end_to_end_metrics = {}
    for name in ("svm", "rf"):
        metrics = eval_end_to_end(pass1_models[name], pass2_models[name], X_test, test_df)
        end_to_end_metrics[name] = metrics
        print(f"  End-to-end [{name.upper()}] block_accuracy={metrics['end_to_end_block_accuracy']:.3f} "
              f"| Pass2-on-matched-TP={metrics['pass2_accuracy_on_matched_true_positives']}")

    print("\nStep 9: save metrics")
    all_metrics = {
        "n_train_images": int(train_df["image_id"].nunique()),
        "n_test_images": int(test_df["image_id"].nunique()),
        "n_train_blocks": int(len(train_df)),
        "n_test_blocks": int(len(test_df)),
        "pass1": pass1_metrics,
        "pass2": pass2_metrics,
        "end_to_end": end_to_end_metrics,
    }
    metrics_path = os.path.join(args.out_dir, "metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, ensure_ascii=False, indent=2)
    print(f"Saved: {metrics_path}")
    print(f"Models saved in: {os.path.join(args.out_dir, 'models')}/")


if __name__ == "__main__":
    main()
