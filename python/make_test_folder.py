import argparse
import os
import shutil

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--img-dir", required=True, help="NEU-DET image folder (searched recursively)")
    p.add_argument("--tv-info", default=os.path.join("..", "mem", "tv_info.txt"))
    p.add_argument("--out-dir", default="demo_test_images")
    p.add_argument("--by-class", action="store_true", help="one subfolder per defect class")
    a = p.parse_args()

    with open(a.tv_info, encoding="utf-8") as f:
        lines = f.read().splitlines()
    if "vector b <-> block:" not in lines:
        raise SystemExit(f"{a.tv_info} has no section 'vector b <-> block:'")
    keys = [l.split(" ", 1)[1] for l in lines[lines.index("vector b <-> block:") + 1:] if l.strip()]
    # seed 0 test images, never seen in training
    test_ids = list(dict.fromkeys(k.split("#")[0] for k in keys))

    paths = {}
    for root, _, files in os.walk(a.img_dir):
        for fn in files:
            stem, ext = os.path.splitext(fn)
            if ext.lower() in IMG_EXTS:
                paths[stem] = os.path.join(root, fn)

    missing = [i for i in test_ids if i not in paths]
    if missing:
        raise SystemExit(f"{len(missing)} images not found in {a.img_dir}, e.g. {missing[:5]}")

    os.makedirs(a.out_dir, exist_ok=True)
    count = {}
    for iid in test_ids:
        cls = iid.rsplit("_", 1)[0]
        count[cls] = count.get(cls, 0) + 1
        dst = os.path.join(a.out_dir, cls) if a.by_class else a.out_dir
        os.makedirs(dst, exist_ok=True)
        shutil.copy2(paths[iid], dst)
    with open(os.path.join(a.out_dir, "image_list.txt"), "w", encoding="utf-8") as f:
        f.write(f"{len(test_ids)} seed 0 test images (never seen in training)\n")
        f.write("\n".join(test_ids) + "\n")
    print(f"Copied {len(test_ids)} test images to {os.path.abspath(a.out_dir)}")
    for c in sorted(count):
        print(f"  {c:<18} {count[c]}")


if __name__ == "__main__":
    main()
