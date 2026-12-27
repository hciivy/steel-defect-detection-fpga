import argparse
import os

import joblib
import numpy as np
import pandas as pd

from task3_baseline_svm_rf import CLASS_NAMES, FEATURE_NAMES, split_by_image


def class_of(image_id: str) -> str:
    return image_id.rsplit("_", 1)[0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="outputs")
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--random-state", type=int, default=42)
    a = p.parse_args()

    df = pd.read_csv(os.path.join(a.out_dir, "block_features.csv"))
    # same split as Task 3
    _, test = split_by_image(df, a.test_size, a.random_state)
    test = test.copy()
    test["img_class"] = test["image_id"].map(class_of)
    X = test[FEATURE_NAMES].values

    for name in ("rf", "svm"):
        p1 = joblib.load(os.path.join(a.out_dir, "models", f"pass1_{name}.joblib"))
        p2 = joblib.load(os.path.join(a.out_dir, "models", f"pass2_{name}.joblib"))
        test["pred_bin"] = p1.predict(X)

        print(f"\n{name.upper()}")
        print("(A) Pass 1 errors by image class")
        print(f"  {'class':<16} {'n_neg':>5} {'FP':>5} {'FP%':>6} | {'n_pos':>7} {'FN':>5} {'FN%':>6}")
        for cls in CLASS_NAMES:
            g = test[test["img_class"] == cls]
            neg, pos = g[g["binary_label"] == 0], g[g["binary_label"] == 1]
            fp = int((neg["pred_bin"] == 1).sum())
            fn = int((pos["pred_bin"] == 0).sum())
            print(f"  {cls:<16} {len(neg):>5} {fp:>5} {fp/max(len(neg),1):>6.1%} | "
                  f"{len(pos):>7} {fn:>5} {fn/max(len(pos),1):>6.1%}")

        # a high hit rate on negative blocks means Pass 2 learned the background
        print("(B) Background test: Pass 2 on negative blocks, compared with the image class")
        neg = test[test["binary_label"] == 0]
        pred = np.array(CLASS_NAMES)[p2.predict(neg[FEATURE_NAMES].values)]
        hit = pred == neg["img_class"].values
        print(f"  Total: {hit.mean():.1%} on {len(neg)} negative blocks (chance ~16.7%)")
        for cls in CLASS_NAMES:
            m = neg["img_class"].values == cls
            if m.sum():
                print(f"  {cls:<16}: {hit[m].mean():>6.1%}  (n={m.sum()})")


if __name__ == "__main__":
    main()
