import argparse
import json
import os
import subprocess
import time
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw, ImageFont

BLK = 50
CLASS_NAMES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
CLASS_SHORT = ["Cr", "In", "Pa", "PS", "RS", "Sc"]
COLORS = [(230, 159, 0), (213, 94, 0), (0, 158, 115), (86, 180, 233), (204, 121, 167), (240, 228, 66)]

# defect_avmm address map, in words
REG, RES = 0x20000, 0x20800
R_CTRL, R_STATUS, R_W, R_H, R_T1, R_NBLK, R_CYC, R_NDEF, R_ID, R_CFG = range(10)
ID_V = 0x44463241


def s32(v):
    v &= 0xFFFFFFFF
    return v - (1 << 32) if v >> 31 else v


# simulated board, bit-exact with the RTL
class SimBoard:

    def __init__(self, golden_json, max_w=640, max_h=480, np_lanes=1):
        from task4g_export_any import mlp_pass, tile_features, to_x
        self._mlp, self._tiles, self._to_x = mlp_pass, tile_features, to_x
        with open(golden_json, encoding="utf-8") as f:
            self.g = json.load(f)
        self.max_w, self.max_h, self.np_lanes = max_w, max_h, np_lanes
        self.img = bytearray(((max_w * max_h + 3) // 4) * 4)
        self.reg = {R_CTRL: 0, R_STATUS: 0, R_W: 200, R_H: 200, R_T1: 1, R_NBLK: 0, R_CYC: 0, R_NDEF: 0}
        self.res = {}

    def write32(self, addr, words):
        if isinstance(words, int):
            words = [words]
        for i, w in enumerate(words):
            a = addr + i
            if a < REG:  # image RAM, 4 pixels per word
                self.img[4 * a:4 * a + 4] = int(w & 0xFFFFFFFF).to_bytes(4, "little")
            elif a - REG == R_CTRL:
                self.reg[R_CTRL] = w & 2
                if w & 4:
                    self.reg[R_STATUS] &= ~2
                if w & 1:
                    self._run()
            elif a - REG in (R_W, R_H):
                self.reg[a - REG] = w & 0x3FF
            elif a - REG == R_T1:
                self.reg[R_T1] = s32(w)

    def read32(self, addr, n=1):
        out = []
        for a in range(addr, addr + n):
            if REG <= a < REG + 16:
                r = a - REG
                v = {R_ID: ID_V, R_CFG: (self.max_h << 20) | (self.max_w << 8) | self.np_lanes}.get(r, self.reg.get(r, 0))
            elif a >= RES:
                b, w = divmod(a - RES, 8)
                v = self.res.get(b, [0] * 8)[w]
            else:
                v = 0
            out.append(v & 0xFFFFFFFF)
        return out

    def _run(self):
        w, h, t1 = self.reg[R_W], self.reg[R_H], self.reg[R_T1]
        if not (BLK <= w <= self.max_w and BLK <= h <= self.max_h):
            raise ValueError(f"size {w}x{h} outside [50, {self.max_w}]x[50, {self.max_h}]")
        img = np.frombuffer(bytes(self.img[:w * h]), dtype=np.uint8).reshape(h, w).astype(np.int64)
        self.res, ndef, last2 = {}, 0, False
        for blk, _, _, r in self._tiles(img):
            x = self._to_x(r, self.g["lod_fb"])
            o1 = self._mlp(x, self.g["pass1"])[0]
            if o1 >= t1:
                o2 = self._mlp(x, self.g["pass2"])
                k = max(range(6), key=lambda i: (o2[i], -i))
                self.res[blk] = [1 | (k << 1) | (1 << 4), o1 & 0xFFFFFFFF] + [v & 0xFFFFFFFF for v in o2]
                ndef += 1
            else:
                self.res[blk] = [0, o1 & 0xFFFFFFFF] + [0] * 6
            last2 = o1 >= t1
        nbx, nby = -(-w // BLK), -(-h // BLK)
        # cycle model for NP = 1
        self.reg[R_CYC] = nbx * nby * 30003 + max(nbx, nby) + 1 + 325 + (419 if last2 else 0)
        self.reg[R_NBLK], self.reg[R_NDEF] = nbx * nby, ndef
        self.reg[R_STATUS] = 2

    def close(self):
        pass


# real board through System Console
class JtagBoard:

    CHUNK = 2048

    def __init__(self, exe, base=0):
        self.base = base
        self.p = subprocess.Popen([exe, "--cli", "--disable_readline"], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        self._tcl('set m [lindex [get_service_paths master] 0]; set c [claim_service master $m ""]; puts ok')

    def _tcl(self, cmd):
        self.p.stdin.write(cmd + "; puts @@END@@\n")
        self.p.stdin.flush()
        out = []
        while True:
            ln = self.p.stdout.readline()
            if not ln:
                raise RuntimeError("system-console exited:\n" + "".join(out))
            if "@@END@@" in ln:
                break
            out.append(ln)
        return "".join(out)

    def write32(self, addr, words):
        if isinstance(words, int):
            words = [words]
        for i in range(0, len(words), self.CHUNK):
            part = words[i:i + self.CHUNK]
            vals = " ".join(f"0x{w & 0xFFFFFFFF:08x}" for w in part)
            self._tcl(f"master_write_32 $c 0x{(self.base + addr + i) * 4:x} {{{vals}}}")

    def read32(self, addr, n=1):
        out = self._tcl(f"puts [master_read_32 $c 0x{(self.base + addr) * 4:x} {n}]")
        vals = [int(t, 16) for t in out.split() if t.startswith("0x")]
        if len(vals) != n:
            raise RuntimeError(f"read {n} words, got {len(vals)}: {out!r}")
        return vals

    def close(self):
        try:
            self._tcl("close_service master $c")
            self.p.stdin.write("exit\n")
            self.p.stdin.flush()
        except Exception:
            pass
        try:
            self.p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.p.kill()  # release the USB-Blaster cable
            self.p.wait()


class DefectAccel:
    def __init__(self, board, f_clk_mhz=50.0):
        self.b, self.f_clk = board, f_clk_mhz
        idv = self.b.read32(REG + R_ID)[0]
        if idv != ID_V:
            raise RuntimeError(f"ID = 0x{idv:08x}, not a defect_avmm (0x{ID_V:08x})")
        cfg = self.b.read32(REG + R_CFG)[0]
        self.max_w, self.max_h, self.np_lanes = (cfg >> 8) & 0xFFF, cfg >> 20, cfg & 0xFF

    def run(self, img_u8, t1=1):
        h, w = img_u8.shape
        if not (BLK <= w <= self.max_w and BLK <= h <= self.max_h):
            raise ValueError(f"image {w}x{h}: must be within [50, {self.max_w}] x [50, {self.max_h}]")
        t0 = time.perf_counter()
        flat = np.ascontiguousarray(img_u8, dtype=np.uint8).ravel()
        flat = np.concatenate([flat, np.zeros((-len(flat)) % 4, np.uint8)])
        words = flat.view("<u4").tolist()
        self.b.write32(0, words)
        self.b.write32(REG + R_W, w)
        self.b.write32(REG + R_H, h)
        self.b.write32(REG + R_T1, t1 & 0xFFFFFFFF)
        t_up = time.perf_counter() - t0
        self.b.write32(REG + R_CTRL, 1)
        for _ in range(100000):
            if self.b.read32(REG + R_STATUS)[0] & 2:
                break
        else:
            raise TimeoutError("STATUS.done never set")
        nblk, cyc, ndef = self.b.read32(REG + R_NBLK, 3)
        raw = self.b.read32(RES, 8 * nblk)
        blocks = []
        nbx = -(-w // BLK)
        xs = [min(b * BLK, w - BLK) for b in range(nbx)]
        ys = [min(b * BLK, h - BLK) for b in range(-(-h // BLK))]
        for b in range(nblk):
            r = raw[8 * b:8 * b + 8]
            o2 = [s32(v) for v in r[2:8]]
            srt = sorted(o2)
            blocks.append({"blk": b, "y0": ys[b // nbx], "x0": xs[b % nbx], "defect": bool(r[0] & 1),
                           "cls": (r[0] >> 1) & 7, "o2_valid": bool(r[0] >> 4 & 1), "o1": s32(r[1]), "o2": o2,
                           "margin2": srt[-1] - srt[-2]})
        return {"w": w, "h": h, "n_blk": nblk, "n_def": ndef, "cycles": cyc,
                "hw_ms": cyc / (self.f_clk * 1e3), "io_s": time.perf_counter() - t0, "upload_s": t_up,
                "blocks": blocks, "t1": t1}


# sheet score, reject threshold scaled by the block count
def economic(res, cfg, t2=0):
    sev = [cfg["severity"][n] for n in CLASS_NAMES]
    unk = max(sev) if cfg.get("severity_unknown", "max") == "max" else float(cfg["severity_unknown"])
    w, h, cf = res["w"], res["h"], cfg["center_frac"]
    score = 0.0
    for b in res["blocks"]:
        if not b["defect"]:
            continue
        cy, cx = b["y0"] + BLK / 2, b["x0"] + BLK / 2
        inside = (h * (1 - cf) / 2 <= cy <= h * (1 + cf) / 2) and (w * (1 - cf) / 2 <= cx <= w * (1 + cf) / 2)
        s = sev[b["cls"]] if b["margin2"] >= t2 else unk
        score += s * (cfg["w_center"] if inside else cfg["w_border"])
    thr = cfg["reject_score"] * res["n_blk"] / 16
    return score, thr, ("REJECT" if score >= thr else "ACCEPT")


def _font(size):
    for f in ("arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    return ImageFont.load_default()


def load_gt(ann_dir, stem):
    if not ann_dir:
        return None
    path = os.path.join(ann_dir, stem + ".xml")
    if not os.path.exists(path):
        return None
    boxes = []
    for o in ET.parse(path).getroot().iter("object"):
        bb = o.find("bndbox")
        boxes.append(tuple(int(float(bb.find(k).text)) for k in ("xmin", "ymin", "xmax", "ymax")) + (o.findtext("name", ""),))
    return boxes


# ground truth per block, same rule as Task 2
def block_gt(gt, res, tau=0.10):
    out = []
    for b in res["blocks"]:
        bx0, by0 = b["x0"], b["y0"]
        best, best_a = -1, 0
        for (xa, ya, xb, yb, name) in gt:
            iw = max(0, min(xb, bx0 + BLK) - max(xa, bx0))
            ih = max(0, min(yb, by0 + BLK) - max(ya, by0))
            if iw * ih > best_a:
                best_a, best = iw * ih, (CLASS_NAMES.index(name) if name in CLASS_NAMES else -1)
        out.append(best if best_a / (BLK * BLK) >= tau else -1)
    return out


def _mark(d, cx, cy, ok, r=8):
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(30, 140, 60) if ok else (220, 30, 30))
    if ok:
        d.line([cx - 4, cy, cx - 1, cy + 4, cx + 5, cy - 4], fill="white", width=2)
    else:
        d.line([cx - 4, cy - 4, cx + 4, cy + 4], fill="white", width=2)
        d.line([cx - 4, cy + 4, cx + 4, cy - 4], fill="white", width=2)


def _label(d, xy, text, color, font):
    x, y = xy
    d.rectangle([x - 2, y, x + d.textlength(text, font=font) + 2, y + 15], fill=(255, 255, 255))
    d.text((x, y), text, fill=color, font=font)


def _dashed_rect(d, box, color, width, dash=8):
    x0, y0, x1, y1 = box
    for (ax, ay, bx, by) in ((x0, y0, x1, y0), (x1, y0, x1, y1), (x1, y1, x0, y1), (x0, y1, x0, y0)):
        n = max(1, int(max(abs(bx - ax), abs(by - ay)) // dash))
        for i in range(0, n, 2):
            t0, t1 = i / n, min(1.0, (i + 1) / n)
            d.line([ax + (bx - ax) * t0, ay + (by - ay) * t0, ax + (bx - ax) * t1, ay + (by - ay) * t1],
                   fill=color, width=width)


DISTRIBUTED = {0, 3}  # crazing, pitted_surface: shade the whole block only
DARK_ONLY = {1, 4}  # inclusion, rolled-in_scale: dark marks only
OUTLINE_DMIN, OUTLINE_MINPX = 6, 30


# software outline, only inside blocks flagged by hardware
def defect_regions(img_u8, res, k=3.0, dmin=OUTLINE_DMIN, min_px=OUTLINE_MINPX, auto=False, alpha=0.35):
    from scipy import ndimage
    h, w = img_u8.shape
    f = ndimage.gaussian_filter(img_u8.astype(np.float32), 1.0)
    bg = ndimage.median_filter(f[::4, ::4], size=25, mode="reflect")
    bg = ndimage.uniform_filter(np.repeat(np.repeat(bg, 4, 0), 4, 1)[:h, :w], size=9)
    dres = f - bg
    r = np.abs(dres)
    # estimate noise on the clean blocks
    clean = np.ones((h, w), bool)
    for b in res["blocks"]:
        if b["defect"]:
            clean[b["y0"]:b["y0"] + BLK, b["x0"]:b["x0"] + BLK] = False
    d0 = (f - bg)[clean] if clean.sum() >= 2 * BLK * BLK else (f - bg).ravel()
    noise = 1.4826 * float(np.median(np.abs(d0 - np.median(d0)))) + 1e-6
    # two level hysteresis as in Canny
    strong = r > max((k + 1.0) * noise, dmin + 4)
    weak = r > max((k - 0.5) * noise, dmin)

    region = np.zeros((h, w), bool)
    dark_only = np.zeros((h, w), bool)
    cls_blk = np.full((h, w), -1, np.int8)
    dist = np.zeros((h, w), bool)
    for b in res["blocks"]:
        if not b["defect"]:
            continue
        y0, x0, c = b["y0"], b["x0"], b["cls"]
        if c in DISTRIBUTED:
            dist[y0:y0 + BLK, x0:x0 + BLK] = True
        else:
            region[y0:y0 + BLK, x0:x0 + BLK] = True
            if c in DARK_ONLY:
                dark_only[y0:y0 + BLK, x0:x0 + BLK] = True
            sub = cls_blk[y0:y0 + BLK, x0:x0 + BLK]
            sub[sub < 0] = c
    polar = ~dark_only | (dres < 0)
    strong &= polar
    weak = ndimage.binary_closing(weak & polar & region, np.ones((3, 3))) & region
    lab, n = ndimage.label(weak)
    keep = np.zeros(n + 1, bool)
    if n:
        keep[np.unique(lab[strong & weak])] = True
        sizes = ndimage.sum(np.ones_like(lab), lab, index=np.arange(n + 1))
        keep &= sizes >= min_px
        keep[0] = False
    m = keep[lab]
    if auto:
        loc = ndimage.maximum_filter(np.where(m, r, 0), size=31)
        if m.any():
            m = m & (r >= alpha * loc)
            m = ndimage.binary_closing(m, np.ones((3, 3))) & region
            lab3, n3 = ndimage.label(m)
            if n3:
                sizes = ndimage.sum(np.ones_like(lab3), lab3, index=np.arange(n3 + 1))
                m = m & (sizes >= min_px)[lab3]
    mask_cls = np.where(m, cls_blk, -1).astype(np.int8)
    _, n_reg = ndimage.label(m)
    return mask_cls, 100.0 * dist.mean(), n_reg, int(m.sum())


def render(img_u8, res, econ, title="", gt=None, cfg=None, outline=False, k=None):
    h, w = img_u8.shape
    sc = max(1, min(4, 640 // max(w, h)))
    base = Image.fromarray(img_u8).convert("RGB").resize((w * sc, h * sc), Image.NEAREST)
    reg = None
    if outline:
        from scipy import ndimage
        mask_cls, cov, n_reg, area = (defect_regions(img_u8, res, 2.0, auto=True) if k is None else defect_regions(img_u8, res, k))
        reg = (cov, n_reg, area)
        arr = np.asarray(base).astype(np.float32)
        for b in res["blocks"]:
            if b["defect"] and b["cls"] in DISTRIBUTED:
                ys, xs = slice(b["y0"] * sc, (b["y0"] + BLK) * sc), slice(b["x0"] * sc, (b["x0"] + BLK) * sc)
                arr[ys, xs] = 0.65 * arr[ys, xs] + 0.35 * np.array(COLORS[b["cls"]], np.float32)
        mc = np.repeat(np.repeat(mask_cls, sc, 0), sc, 1)
        if sc > 1:
            m = ndimage.zoom((mask_cls >= 0).astype(np.float32), sc, order=1)[:h * sc, :w * sc] > 0.5
            mc = np.where(m, ndimage.grey_dilation(mc, size=(sc + 1, sc + 1)), -1)
        m = mc >= 0
        edge = m & ~ndimage.binary_erosion(m, iterations=max(1, sc // 2 + 1))
        for c in set(np.unique(mc[m]).tolist()):
            col = np.array(COLORS[c], np.float32)
            sel = mc == c
            arr[sel] = 0.7 * arr[sel] + 0.3 * col
            arr[sel & edge] = col
        base = Image.fromarray(arr.clip(0, 255).astype(np.uint8))
    legend_h, head_h = (46 if gt is not None else 26), 70
    out = Image.new("RGB", (max(base.width, 640), base.height + head_h + legend_h), (255, 255, 255))
    ox = (out.width - base.width) // 2
    out.paste(base, (ox, head_h))
    d = ImageDraw.Draw(out)
    f1, f2, f3 = _font(22), _font(14), _font(12)
    score, thr, dec = econ
    col = (200, 40, 40) if dec == "REJECT" else (30, 140, 60)
    d.rectangle([0, 0, out.width, head_h - 1], fill=col)
    d.text((10, 4), f"{dec}  (score {score:.0f} / threshold {thr:.0f})", fill="white", font=f1)
    d.text((10, 32), f"{title}   {w}x{h}   {res['n_def']}/{res['n_blk']} defective   t1 = {res['t1']}",
           fill="white", font=f3)
    line3 = f"Hardware: {res['cycles']} cycles = {res['hw_ms']:.2f} ms   Transfer:  {res['io_s'] * 1e3:.0f} ms"
    if reg is not None:
        line3 += f"   |  Distributed cover {reg[0]:.0f}%  ·  {reg[1]} regions, {reg[2]} px"
    d.text((10, 50), line3, fill="white", font=f3)
    for b in res["blocks"]:
        if not b["defect"]:
            continue
        x0, y0 = b["x0"] * sc + ox, b["y0"] * sc + head_h
        c = COLORS[b["cls"]]
        d.rectangle([x0 + 1, y0 + 1, x0 + BLK * sc - 2, y0 + BLK * sc - 2], outline=c,
                    width=(1 if outline else max(2, sc)))
        d.rectangle([x0 + 2, y0 + 2, x0 + 2 + 20, y0 + 2 + 15], fill=c)
        d.text((x0 + 4, y0 + 2), CLASS_SHORT[b["cls"]], fill="black", font=f3)
    n_ok = None
    if gt is not None:
        for (xa, ya, xb, yb, _) in gt:
            r = (xa * sc + ox, ya * sc + head_h, xb * sc + ox, yb * sc + head_h)
            d.rectangle(r, outline=(0, 0, 0), width=max(2, sc - 1))
            _dashed_rect(d, r, (255, 255, 255), max(2, sc - 1))
        gtb = block_gt(gt, res)
        n_ok = 0
        for b, t in zip(res["blocks"], gtb):
            pred = b["cls"] if b["defect"] else -1
            x0, y0 = b["x0"] * sc + ox, b["y0"] * sc + head_h
            x1, y1 = x0 + BLK * sc - 1, y0 + BLK * sc - 1
            if pred == t:
                n_ok += 1
                if pred != -1:
                    _mark(d, x1 - 12, y0 + 11, True)
            elif pred == -1:
                _dashed_rect(d, (x0 + 4, y0 + 4, x1 - 4, y1 - 4), (220, 30, 30), max(2, sc), dash=6)
                _label(d, (x0 + 8, y1 - 21), "miss: " + CLASS_SHORT[t], (220, 30, 30), f3)
            else:
                _mark(d, x1 - 12, y0 + 11, False)
                _label(d, (x0 + 6, y1 - 19), "true: " + ("none" if t == -1 else CLASS_SHORT[t]), (220, 30, 30), f3)
        txt = f"{n_ok}/{res['n_blk']} blocks correct"
        d.text((out.width - 10 - d.textlength(txt, font=f2), 8), txt, fill="white", font=f2)
        if cfg is not None:
            # decision from the ground truth
            ores = dict(res, blocks=[dict(b, defect=(t != -1), cls=max(t, 0), margin2=1 << 30)
                                     for b, t in zip(res["blocks"], gtb)])
            osc, _, odec = economic(ores, cfg)
            txt = f"Ground truth: {odec} ({osc:.0f})"
            ok = odec == dec
            bw = d.textlength(txt, font=f2) + 10
            d.rectangle([out.width - 12 - bw, 30, out.width - 8, 50], fill=(255, 255, 255))
            d.text((out.width - 7 - bw, 32), txt, fill=(30, 140, 60) if ok else (200, 40, 40), font=f2)
    x = 6
    ly = base.height + head_h + 6
    for k, n in enumerate(CLASS_NAMES):
        d.rectangle([x, ly, x + 12, ly + 12], fill=COLORS[k])
        d.text((x + 16, ly - 1), n, fill="black", font=f3)
        x += 18 + int(d.textlength(n, font=f3)) + 12
    if gt is not None:
        x, ly = 6, ly + 20
        items = [("box", "ground truth box"), ("ok", "correct"), ("ng", "wrong (true: ...)"), ("miss", "missed"),
                 (None, "(block label τ = 0.10)")]
        for kind, txt in items:
            if kind == "box":
                _dashed_rect(d, (x, ly, x + 12, ly + 12), (90, 90, 90), 1, dash=3)
            elif kind in ("ok", "ng"):
                _mark(d, x + 6, ly + 6, kind == "ok", r=7)
            elif kind == "miss":
                _dashed_rect(d, (x, ly, x + 12, ly + 12), (220, 30, 30), 2, dash=3)
            tx = x + (16 if kind else 0)
            d.text((tx, ly - 1), txt, fill="black", font=f3)
            x = tx + int(d.textlength(txt, font=f3)) + 14
    return out


def load_cfg(path_chosen, path_cfg):
    cfg = {"severity": {"crazing": 1, "inclusion": 3, "patches": 2, "pitted_surface": 2, "rolled-in_scale": 2,
                        "scratches": 3}, "severity_unknown": "max", "center_frac": 0.5, "w_center": 2.0,
           "w_border": 1.0, "reject_score": 28.0}
    if path_cfg and os.path.exists(path_cfg):
        with open(path_cfg, encoding="utf-8") as f:
            cfg.update(json.load(f))
    t1, t2 = 1, 0
    if path_chosen and os.path.exists(path_chosen):
        with open(path_chosen, encoding="utf-8") as f:
            fin = json.load(f).get("final", {})
        t1, t2 = int(fin.get("t1", 1)), int(fin.get("t2", 0))
        if "B" in str(fin.get("config", "")) and "sys_rs" in fin:
            cfg["reject_score"] = float(fin["sys_rs"])
    return cfg, t1, t2


def make_board(a):
    if a.board == "sim":
        return SimBoard(a.golden_json)
    return JtagBoard(a.sysconsole, a.base)


def process(acc, path, t1, t2, cfg, out_dir, ann_dir=None, outline=False, k=None):
    img = np.array(Image.open(path).convert("L"), dtype=np.uint8)
    res = acc.run(img, t1)
    econ = economic(res, cfg, t2)
    stem = os.path.splitext(os.path.basename(path))[0]
    pic = render(img, res, econ, os.path.basename(path), load_gt(ann_dir, stem), cfg, outline, k)
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, stem + "_result.png")
    pic.save(out)
    return res, econ, pic, out


def gui(acc, t1, t2, cfg, out_dir, ann_dir=None, outline=False, k=None):
    import tkinter as tk
    from tkinter import filedialog, messagebox
    from PIL import ImageTk

    root = tk.Tk()
    root.title("Steel surface defect detection - defect_avmm")
    top = tk.Frame(root)
    top.pack(fill="x", padx=6, pady=6)
    tk.Label(top, text="t1:").pack(side="left")
    t1v = tk.StringVar(value=str(t1))
    tk.Entry(top, textvariable=t1v, width=8).pack(side="left", padx=4)
    gtv = tk.BooleanVar(value=bool(ann_dir))
    if ann_dir:
        tk.Checkbutton(top, text="Show ground truth", variable=gtv).pack(side="left", padx=4)
    olv = tk.BooleanVar(value=outline)
    tk.Checkbutton(top, text="Outline defects", variable=olv).pack(side="left", padx=4)
    tk.Label(top, text="k:").pack(side="left")
    kv = tk.StringVar(value="auto" if k is None else str(k))
    tk.Entry(top, textvariable=kv, width=5).pack(side="left", padx=4)
    last = {"p": None}
    status = tk.StringVar(value=f"Board: {acc.max_w}x{acc.max_h} max, NP = {acc.np_lanes}. Choose an image to run.")
    lbl = tk.Label(root)
    lbl.pack(padx=6, pady=6)

    def pick():
        p = filedialog.askopenfilename(filetypes=[("Images", "*.bmp *.png *.jpg *.jpeg *.tif"), ("All files", "*.*")])
        if p:
            last["p"] = p
            run_cur()

    def run_cur():
        p = last["p"]
        if not p:
            return
        try:
            res, econ, pic, out = process(acc, p, int(t1v.get()), t2, cfg, out_dir, ann_dir if gtv.get() else None,
                                          olv.get(), None if kv.get().strip().lower() in ('', 'auto') else float(kv.get()))
        except Exception as e:
            messagebox.showerror("Error", str(e))
            return
        tkimg = ImageTk.PhotoImage(pic)
        lbl.configure(image=tkimg)
        lbl.image = tkimg
        status.set(f"{econ[2]}: {res['n_def']}/{res['n_blk']} blocks, hardware {res['hw_ms']:.2f} ms, "
                   f"transfer {res['io_s'] * 1e3:.0f} ms. Saved {out}")

    tk.Button(top, text="Choose image...", command=pick).pack(side="left", padx=8)
    tk.Button(top, text="Run again", command=run_cur).pack(side="left")
    tk.Label(root, textvariable=status, anchor="w").pack(fill="x", padx=6, pady=(0, 6))
    root.mainloop()


def main():
    p = argparse.ArgumentParser(description="PC <-> defect_avmm: pick an image, run it on the real or simulated board, draw the result")
    p.add_argument("--board", choices=["sim", "jtag"], default="sim")
    p.add_argument("--img", nargs="*", default=[])
    p.add_argument("--gui", action="store_true")
    p.add_argument("--t1", type=int, default=None, help="Pass 1 threshold (default: final Task 8 value, or 1)")
    p.add_argument("--f-clk", type=float, default=50.0, help="core clock in MHz, converts cycles to ms")
    p.add_argument("--golden-json", default=os.path.join("outputs", "task4c", "golden", "mlp_q_seed0.json"))
    p.add_argument("--chosen", default=os.path.join("outputs", "task8", "task8_chosen.json"))
    p.add_argument("--config", default=None, help="task8_config.json, if the economic rule was edited")
    p.add_argument("--sysconsole", default="system-console")
    p.add_argument("--base", type=lambda s: int(s, 0), default=0, help="base word address of defect_avmm")
    p.add_argument("--out-dir", default="demo_results")
    p.add_argument("--ann-dir", default=None, help="NEU-DET ANNOTATIONS folder (XML), draws the ground truth")
    p.add_argument("--outline", action="store_true", help="outline discrete defects, shade distributed blocks")
    p.add_argument("--k", default="auto", help="'auto' (threshold per mark) or a number, lower is more sensitive")
    a = p.parse_args()

    cfg, t1, t2 = load_cfg(a.chosen, a.config)
    kval = None if str(a.k).lower() == "auto" else float(a.k)
    if a.t1 is not None:
        t1 = a.t1
    board = make_board(a)
    try:
        acc = DefectAccel(board, a.f_clk)
        print(f"Connected to defect_avmm ({a.board}): max {acc.max_w}x{acc.max_h}, NP = {acc.np_lanes}, "
              f"t1 = {t1}, t2 = {t2}, score threshold = {cfg['reject_score']} / 16 blocks")
        if a.gui:
            gui(acc, t1, t2, cfg, a.out_dir, a.ann_dir, a.outline, kval)
        for path in a.img:
            try:
                res, econ, _, out = process(acc, path, t1, t2, cfg, a.out_dir, a.ann_dir, a.outline, kval)
            except (ValueError, OSError) as e:
                print(f"{os.path.basename(path)}: SKIPPED - {e}")
                continue
            cls = [CLASS_SHORT[b["cls"]] if b["defect"] else "." for b in res["blocks"]]
            print(f"{os.path.basename(path)} {res['w']}x{res['h']}: {econ[2]} (score {econ[0]:.0f} / {econ[1]:.0f}), "
                  f"{res['n_def']}/{res['n_blk']} blocks, {res['cycles']} cycles = {res['hw_ms']:.2f} ms @ {a.f_clk:g} MHz, "
                  f"transfer {res['io_s'] * 1e3:.0f} ms")
            print("  " + " ".join(cls))
            print(f"  -> {out}")
    finally:
        board.close()


if __name__ == "__main__":
    main()
