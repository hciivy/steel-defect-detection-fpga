import argparse
import csv
import glob
import json
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import List, Optional

GRID_DIM = 4
OVERLAP_THRESHOLD = 0.10  # positive when defects cover >= 10% of the block
CLASS_NAMES = [
    "crazing", "inclusion", "patches",
    "pitted_surface", "rolled-in_scale", "scratches",
]
CLASS_TO_ID = {name: i for i, name in enumerate(CLASS_NAMES)}


@dataclass
class BBox:
    xmin: float
    ymin: float
    xmax: float
    ymax: float
    class_name: str


@dataclass
class Block:
    row: int
    col: int
    xmin: float
    ymin: float
    xmax: float
    ymax: float
    grid_dim: int = GRID_DIM

    @property
    def idx(self) -> int:
        return self.row * self.grid_dim + self.col

    @property
    def area(self) -> float:
        return (self.xmax - self.xmin) * (self.ymax - self.ymin)


def parse_voc_annotation(xml_path: str):
    tree = ET.parse(xml_path)
    root = tree.getroot()

    size = root.find("size")
    width = int(size.find("width").text)
    height = int(size.find("height").text)

    boxes = []
    for obj in root.findall("object"):
        name = obj.find("name").text.strip()
        bnd = obj.find("bndbox")
        boxes.append(BBox(
            xmin=float(bnd.find("xmin").text),
            ymin=float(bnd.find("ymin").text),
            xmax=float(bnd.find("xmax").text),
            ymax=float(bnd.find("ymax").text),
            class_name=name,
        ))
    return width, height, boxes


def build_grid(img_w: int, img_h: int, grid_dim: int = GRID_DIM) -> List[Block]:
    block_w = img_w / grid_dim
    block_h = img_h / grid_dim
    blocks = []
    for r in range(grid_dim):
        for c in range(grid_dim):
            blocks.append(Block(
                row=r, col=c,
                xmin=c * block_w, ymin=r * block_h,
                xmax=(c + 1) * block_w, ymax=(r + 1) * block_h,
                grid_dim=grid_dim,
            ))
    return blocks


def intersection_area(a: BBox, b: Block) -> float:
    ix0 = max(a.xmin, b.xmin)
    iy0 = max(a.ymin, b.ymin)
    ix1 = min(a.xmax, b.xmax)
    iy1 = min(a.ymax, b.ymax)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    return (ix1 - ix0) * (iy1 - iy0)


def label_image(img_w: int, img_h: int, boxes: List[BBox],
                 grid_dim: int = GRID_DIM, threshold: float = OVERLAP_THRESHOLD):
    blocks = build_grid(img_w, img_h, grid_dim)
    results = []

    for blk in blocks:
        # with several boxes, keep the one covering most of the block
        best_ratio = 0.0
        best_class = None
        for box in boxes:
            inter = intersection_area(box, blk)
            if inter <= 0:
                continue
            ratio = inter / blk.area
            if ratio > best_ratio:
                best_ratio = ratio
                best_class = box.class_name

        is_positive = best_ratio >= threshold
        results.append({
            "block_idx": blk.idx,
            "row": blk.row,
            "col": blk.col,
            "binary_label": int(is_positive),
            "class_label": best_class if is_positive else None,
            "class_id": CLASS_TO_ID[best_class] if is_positive else -1,
            "overlap_ratio": round(best_ratio, 4),
        })
    return results


def process_dataset(annotation_dir: str, output_csv: str, output_json: str,
                     grid_dim: int = GRID_DIM, threshold: float = OVERLAP_THRESHOLD):
    xml_files = sorted(glob.glob(os.path.join(annotation_dir, "*.xml")))
    if not xml_files:
        raise FileNotFoundError(f"No .xml file found in {annotation_dir}")

    all_rows = []
    all_json = {}

    for xml_path in xml_files:
        image_id = os.path.splitext(os.path.basename(xml_path))[0]
        img_w, img_h, boxes = parse_voc_annotation(xml_path)
        block_labels = label_image(img_w, img_h, boxes, grid_dim, threshold)

        all_json[image_id] = block_labels
        for blk in block_labels:
            all_rows.append({"image_id": image_id, **blk})

    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "image_id", "block_idx", "row", "col",
            "binary_label", "class_label", "class_id", "overlap_ratio",
        ])
        writer.writeheader()
        writer.writerows(all_rows)

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(all_json, f, ensure_ascii=False, indent=2)

    total_blocks = len(all_rows)
    pos_blocks = sum(r["binary_label"] for r in all_rows)
    print(f"Images              : {len(xml_files)}")
    print(f"Blocks              : {total_blocks}")
    print(f"Positive (defective) : {pos_blocks} ({pos_blocks/total_blocks:.1%})")
    print(f"Negative            : {total_blocks - pos_blocks} "
          f"({1 - pos_blocks/total_blocks:.1%})")

    per_class = {}
    for r in all_rows:
        if r["binary_label"]:
            per_class[r["class_label"]] = per_class.get(r["class_label"], 0) + 1
    if per_class:
        print("Positive blocks per class:")
        for cls, cnt in sorted(per_class.items(), key=lambda x: -x[1]):
            print(f"  - {cls:<16s}: {cnt}")

    return all_rows


def visualize_labels(image_path: str, img_w: int, img_h: int, boxes: List[BBox],
                      block_labels: List[dict], grid_dim: int = GRID_DIM,
                      save_path: Optional[str] = None):
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    from PIL import Image

    img = Image.open(image_path)
    fig, ax = plt.subplots(1, figsize=(6, 6))
    ax.imshow(img)

    for box in boxes:
        rect = patches.Rectangle(
            (box.xmin, box.ymin), box.xmax - box.xmin, box.ymax - box.ymin,
            linewidth=2, edgecolor="red", facecolor="none")
        ax.add_patch(rect)

    blocks = build_grid(img_w, img_h, grid_dim)
    for blk, lbl in zip(blocks, block_labels):
        color = "lime" if lbl["binary_label"] else "gray"
        alpha = 0.35 if lbl["binary_label"] else 0.05
        rect = patches.Rectangle(
            (blk.xmin, blk.ymin), blk.xmax - blk.xmin, blk.ymax - blk.ymin,
            linewidth=1, edgecolor=color, facecolor=color, alpha=alpha)
        ax.add_patch(rect)
        if lbl["binary_label"]:
            ax.text(blk.xmin + 2, blk.ymin + 10, lbl["class_label"][:4],
                     color="white", fontsize=6)

    ax.set_axis_off()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
        plt.close(fig)
    else:
        plt.show()


def main():
    parser = argparse.ArgumentParser(description="NEU-DET -> 16-block grid labels")
    parser.add_argument("--ann-dir", required=True, help="folder with the VOC .xml files")
    parser.add_argument("--out-csv", default="block_labels.csv")
    parser.add_argument("--out-json", default="block_labels.json")
    parser.add_argument("--grid-dim", type=int, default=GRID_DIM)
    parser.add_argument("--threshold", type=float, default=OVERLAP_THRESHOLD)
    args = parser.parse_args()

    process_dataset(
        annotation_dir=args.ann_dir,
        output_csv=args.out_csv,
        output_json=args.out_json,
        grid_dim=args.grid_dim,
        threshold=args.threshold,
    )


if __name__ == "__main__":
    main()
