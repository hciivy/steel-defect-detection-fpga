import argparse
import os

import numpy as np
from PIL import Image, ImageDraw

import defect_pc as dp


def caption_bar(width, text, font, h=30):
    bar = Image.new("RGB", (width, h), (255, 255, 255))
    d = ImageDraw.Draw(bar)
    d.text(((width - d.textlength(text, font=font)) / 2, 6), text, fill="black", font=font)
    return bar


def row_for(acc, path, t1s, t2, cfg, ann_dir, k):
    img = np.array(Image.open(path).convert("L"), dtype=np.uint8)
    stem = os.path.splitext(os.path.basename(path))[0]
    gt = dp.load_gt(ann_dir, stem)
    panels = []
    for t1 in t1s:
        res = acc.run(img, t1)
        econ = dp.economic(res, cfg, t2)
        panels.append(dp.render(img, res, econ, os.path.basename(path), gt, cfg, outline=True, k=k))
    H = panels[0].height
    h, w = img.shape
    sc = max(1, min(4, 640 // max(w, h)))
    # align the input image with the result panels
    orig = Image.new("RGB", (max(w * sc, 300), H), (255, 255, 255))
    orig.paste(Image.fromarray(img).convert("RGB").resize((w * sc, h * sc), Image.NEAREST),
               ((orig.width - w * sc) // 2, 70))
    od = ImageDraw.Draw(orig)
    f1, f3 = dp._font(22), dp._font(13)
    od.rectangle([0, 0, orig.width, 69], fill=(70, 70, 70))
    od.text((10, 8), "Input image", fill="white", font=f1)
    od.text((10, 40), f"{os.path.basename(path)}   {w}x{h}", fill="white", font=f3)
    tiles = [orig] + panels
    caps = ["(a) Input image"] + [f"({chr(98 + i)}) t1 = {t}" for i, t in enumerate(t1s)]
    gap = 16
    W = sum(t.width for t in tiles) + gap * (len(tiles) - 1)
    row = Image.new("RGB", (W, H + 30), (255, 255, 255))
    x = 0
    for t, c in zip(tiles, caps):
        row.paste(t, (x, 0))
        row.paste(caption_bar(t.width, c, dp._font(15)), (x, H))
        x += t.width + gap
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--img", nargs="+", required=True)
    p.add_argument("--t1", nargs="+", type=int, default=[1, -1495])
    p.add_argument("--k", default="auto")
    p.add_argument("--ann-dir", default=None)
    p.add_argument("--golden-json", default=os.path.join("outputs", "task4c", "golden", "mlp_q_seed0.json"))
    p.add_argument("--chosen", default=os.path.join("outputs", "task8", "task8_chosen.json"))
    p.add_argument("--out", default=os.path.join("demo_results", "comparison.png"))
    a = p.parse_args()

    cfg, _, t2 = dp.load_cfg(a.chosen, None)
    k = None if str(a.k).lower() == "auto" else float(a.k)
    acc = dp.DefectAccel(dp.SimBoard(a.golden_json))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    rows = []
    for path in a.img:
        r = row_for(acc, path, a.t1, t2, cfg, a.ann_dir, k)
        one = os.path.join(os.path.dirname(os.path.abspath(a.out)),
                           os.path.splitext(os.path.basename(path))[0] + "_comparison.png")
        r.save(one)
        print(f"  {one}")
        rows.append(r)
    W = max(r.width for r in rows)
    fig = Image.new("RGB", (W, sum(r.height for r in rows) + 20 * (len(rows) - 1)), (255, 255, 255))
    y = 0
    for r in rows:
        fig.paste(r, ((W - r.width) // 2, y))
        y += r.height + 20
    fig.save(a.out)
    print(f"Figure: {a.out} ({len(rows)} images x {1 + len(a.t1)} panels)")


if __name__ == "__main__":
    main()
