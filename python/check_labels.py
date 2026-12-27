import argparse
import csv
import glob
import os
import random
from collections import Counter, defaultdict

from neu_det_grid_pipeline import (
    CLASS_NAMES, parse_voc_annotation, label_image, visualize_labels,
)

TAUS = [0.10, 0.25, 0.50, 0.75]


# image name is <class>_<number>
def class_of(image_id: str) -> str:
    return image_id.rsplit("_", 1)[0]


def sweep(csv_path: str):
    with open(csv_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    n = len(rows)

    print("(1) Sweep tau")
    print(f"{'tau':>5} | {'%pos':>7} | " + " ".join(f"{c[:9]:>9}" for c in CLASS_NAMES))
    for tau in TAUS:
        pos = [r for r in rows if float(r["overlap_ratio"]) >= tau]
        cnt = Counter(r["class_label"] for r in pos)
        print(f"{tau:>5.2f} | {len(pos)/n:>6.1%} | "
              + " ".join(f"{cnt.get(c, 0):>9}" for c in CLASS_NAMES))

    print("\n(2) Images with 16/16 positive blocks (tau=0.10)")
    per_img = defaultdict(list)
    for r in rows:
        per_img[r["image_id"]].append(float(r["overlap_ratio"]))
    full, total = Counter(), Counter()
    for iid, ratios in per_img.items():
        cls = class_of(iid)
        total[cls] += 1
        if all(x >= 0.10 for x in ratios):
            full[cls] += 1
    for cls in CLASS_NAMES:
        if total[cls]:
            print(f"  {cls:<16s}: {full[cls]:>4}/{total[cls]} images ({full[cls]/total[cls]:.1%})")


def draw(img_dir, ann_dir, out_dir, n_per_class, tau, seed):
    os.makedirs(out_dir, exist_ok=True)
    random.seed(seed)
    by_cls = defaultdict(list)
    for x in sorted(glob.glob(os.path.join(ann_dir, "*.xml"))):
        iid = os.path.splitext(os.path.basename(x))[0]
        by_cls[class_of(iid)].append(x)

    saved = 0
    for cls, files in sorted(by_cls.items()):
        for x in random.sample(files, min(n_per_class, len(files))):
            iid = os.path.splitext(os.path.basename(x))[0]
            imgs = glob.glob(os.path.join(img_dir, iid + ".*"))
            if not imgs:
                print(f"  [!] No image found for {iid}")
                continue
            w, h, boxes = parse_voc_annotation(x)
            lbl = label_image(w, h, boxes, threshold=tau)
            visualize_labels(imgs[0], w, h, boxes, lbl,
                             save_path=os.path.join(out_dir, f"{iid}_tau{tau:.2f}.png"))
            saved += 1
    print(f"\n(3) Saved {saved} images to: {os.path.abspath(out_dir)}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--img-dir", required=True)
    p.add_argument("--ann-dir", required=True)
    p.add_argument("--csv", default="block_labels.csv")
    p.add_argument("--out-dir", default="vis_check")
    p.add_argument("--n-per-class", type=int, default=3)
    p.add_argument("--tau", type=float, default=0.10)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    sweep(a.csv)
    draw(a.img_dir, a.ann_dir, a.out_dir, a.n_per_class, a.tau, a.seed)


if __name__ == "__main__":
    main()
