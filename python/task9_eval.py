import argparse
import json
import os

import numpy as np
import pandas as pd

CLASS_NAMES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]

N_IN, N_HID, K2 = 16, 16, 6
MAC_P1 = N_IN * N_HID + N_HID * 1
MAC_P2 = N_IN * N_HID + N_HID * K2
CYC_P1 = N_HID * (N_IN + 3) + 1 * (N_HID + 3) + 3  # 326
CYC_P2 = N_HID * (N_IN + 3) + K2 * (N_HID + 3) + 3  # 421
BLK = 50
CYC_FEAT = 2500 + 2 + 11 * 2500 + 1  # 30003


def f1(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def main():
    p = argparse.ArgumentParser(description="Task 9: accuracy, gating, throughput, PPA")
    p.add_argument("--blocks", default=os.path.join("outputs", "task8", "block_outputs.csv"))
    p.add_argument("--task8-dir", default=os.path.join("outputs", "task8"))
    p.add_argument("--out-dir", default=os.path.join("outputs", "task9"))
    p.add_argument("--fclk-mhz", type=float, default=100.0, help="clock used for timing figures (SDC constraint)")
    p.add_argument("--sizes", nargs="+", default=["200x200", "520x310", "640x480", "1920x1080"],
                   help="image sizes for the throughput table (WxH)")
    # figures of the fixed 200x200 core, update after recompiling
    p.add_argument("--alm", type=int, default=1320)
    p.add_argument("--alm-total", type=int, default=41910)
    p.add_argument("--regs", type=int, default=1305)
    p.add_argument("--dsp", type=int, default=9)
    p.add_argument("--dsp-total", type=int, default=112)
    p.add_argument("--bram-bits", type=int, default=0)
    p.add_argument("--fmax-mhz", type=float, default=109.53, help="Slow 1100mV 85C")
    p.add_argument("--setup-slack", type=float, default=0.870)
    p.add_argument("--hold-slack", type=float, default=0.226)
    p.add_argument("--p-dyn-mw", type=float, default=22.50, help="core dynamic, vectorless 12.5%%")
    p.add_argument("--p-static-mw", type=float, default=411.36)
    p.add_argument("--p-io-mw", type=float, default=8.45)
    p.add_argument("--p-total-mw", type=float, default=442.30)
    p.add_argument("--p-cls-mw", type=float, default=7.94)
    p.add_argument("--p-feat-mw", type=float, default=6.98)
    p.add_argument("--p-pack-mw", type=float, default=3.04)
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    b = pd.read_csv(a.blocks)
    n = len(b)
    gt_def = b["gt_def"].to_numpy().astype(int)
    gt_cls = b["gt_cls"].to_numpy().astype(int)
    # gating: Pass 2 runs only when o1 > 0
    run2 = (b["o1"].to_numpy() > 0)
    cls = b["cls"].to_numpy().astype(int)
    pred = np.where(run2, cls, -1)
    truth = np.where(gt_def == 1, gt_cls, -1)
    n_img = b["image_id"].nunique()

    tp1 = int(np.sum(run2 & (gt_def == 1)))
    fp1 = int(np.sum(run2 & (gt_def == 0)))
    fn1 = int(np.sum(~run2 & (gt_def == 1)))
    tn1 = int(np.sum(~run2 & (gt_def == 0)))
    d = gt_def == 1
    p2_or = cls[d] == gt_cls[d]  # Pass 2 oracle
    f1s = []
    for k in range(K2):
        tp = int(np.sum((cls[d] == k) & (gt_cls[d] == k)))
        fp = int(np.sum((cls[d] == k) & (gt_cls[d] != k)))
        fn = int(np.sum((cls[d] != k) & (gt_cls[d] == k)))
        f1s.append(f1(tp, fp, fn))
    e2e = float(np.mean(pred == truth))
    acc = pd.DataFrame([
        ("images / blocks", f"{n_img} / {n}"),
        ("defective block share (ground truth)", np.mean(gt_def)),
        ("P1 precision", tp1 / max(tp1 + fp1, 1)),
        ("P1 recall", tp1 / max(tp1 + fn1, 1)),
        ("P1 F1", f1(tp1, fp1, fn1)),
        ("P1 accuracy", (tp1 + tn1) / n),
        ("P2 accuracy (oracle)", float(np.mean(p2_or))),
        ("P2 F1 macro (oracle)", float(np.mean(f1s))),
        ("end-to-end accuracy", e2e),
    ], columns=["metric", "value"])
    acc.to_csv(os.path.join(a.out_dir, "task9_accuracy.csv"), index=False)

    rows = []
    for k, nm in enumerate(CLASS_NAMES):
        m = d & (gt_cls == k)
        rows.append({"class": nm, "blocks": int(m.sum()),
                     "P1 recall (not dropped by gating)": float(np.mean(run2[m])) if m.any() else np.nan,
                     "P2 recall (oracle)": float(np.mean(cls[m] == k)) if m.any() else np.nan,
                     "E2E recall": float(np.mean(pred[m] == k)) if m.any() else np.nan})
    m = gt_def == 0
    rows.append({"class": "no defect", "blocks": int(m.sum()),
                 "P1 recall (not dropped by gating)": float(np.mean(~run2[m])) if m.any() else np.nan,
                 "P2 recall (oracle)": np.nan, "E2E recall": float(np.mean(pred[m] == -1)) if m.any() else np.nan})
    pcls = pd.DataFrame(rows)
    pcls.to_csv(os.path.join(a.out_dir, "task9_per_class.csv"), index=False)

    labels = [-1] + list(range(K2))
    names = ["no defect"] + CLASS_NAMES
    cm = pd.DataFrame(0, index=names, columns=names)
    for t, q in zip(truth, pred):
        cm.iloc[labels.index(t), labels.index(q)] += 1
    cm.to_csv(os.path.join(a.out_dir, "task9_confusion.csv"))

    r = float(np.mean(run2))
    mac_g = MAC_P1 + r * MAC_P2
    mac_ng = MAC_P1 + MAC_P2
    cyc_g = CYC_P1 + r * CYC_P2
    cyc_ng = CYC_P1 + CYC_P2
    gating = pd.DataFrame([
        ("blocks running Pass 2", r, 1.0, ""),
        ("blocks running Pass 2 without a defect (P1 FP)", fp1 / n, (n - d.sum()) / n, ""),
        ("defective blocks dropped by gating (P1 FN)", fn1 / n, 0.0, "running Pass 2 anyway would not recover them: "
         "when o1 <= 0 the final result is no defect by specification"),
        ("MAC / block", mac_g, mac_ng, f"-{1 - mac_g / mac_ng:.1%}"),
        ("classifier cycles / block", cyc_g, cyc_ng, f"-{1 - cyc_g / cyc_ng:.1%}"),
        ("classifier busy share of a block period", cyc_g / CYC_FEAT, cyc_ng / CYC_FEAT,
         "the classifier overlaps feature extraction, throughput is unaffected"),
    ], columns=["metric", "with gating", "always Pass 2", "note"])
    gating.to_csv(os.path.join(a.out_dir, "task9_gating.csv"), index=False)

    tr = []
    for s in a.sizes:
        w, h = (int(v) for v in s.lower().split("x"))
        nb = -(-w // BLK) * -(-h // BLK)
        cyc = nb * CYC_FEAT + CYC_P1 + CYC_P2  # worst case: the last block also runs Pass 2
        t_ms = cyc / (a.fclk_mhz * 1e3)
        tr.append({"image": s, "blocks": nb, "cycles / image": cyc, f"time @ {a.fclk_mhz:g} MHz (ms)": t_ms,
                   "images / s": 1000 / t_ms, "pixels / cycle": w * h / cyc,
                   f"dynamic energy / image (uJ, {a.p_dyn_mw:g} mW)": a.p_dyn_mw * t_ms})
    thr = pd.DataFrame(tr)
    thr.to_csv(os.path.join(a.out_dir, "task9_throughput.csv"), index=False)

    ppa = pd.DataFrame([
        ("Device", "Cyclone V 5CSXFC6D6F31C6 (DE10-Standard)"),
        ("ALM", f"{a.alm} / {a.alm_total} ({a.alm / a.alm_total:.1%})"),
        ("Registers", a.regs),
        ("DSP", f"{a.dsp} / {a.dsp_total} ({a.dsp / a.dsp_total:.1%})"),
        ("Block RAM (bit)", a.bram_bits),
        ("Fmax (Slow 1100mV 85C)", f"{a.fmax_mhz:.2f} MHz"),
        ("Setup / hold slack @ 10 ns", f"+{a.setup_slack:.3f} / +{a.hold_slack:.3f} ns"),
        ("Core dynamic power @ 100 MHz", f"{a.p_dyn_mw:.2f} mW (vectorless 12.5%, low confidence)"),
        ("  classifier_seq / hw16q_feat / hw16q_pack", f"{a.p_cls_mw:.2f} / {a.p_feat_mw:.2f} / {a.p_pack_mw:.2f} mW"),
        ("Static power (whole chip)", f"{a.p_static_mw:.2f} mW"),
        ("I/O", f"{a.p_io_mw:.2f} mW"),
        ("Total", f"{a.p_total_mw:.2f} mW"),
    ], columns=["item", "value"])
    ppa.to_csv(os.path.join(a.out_dir, "task9_ppa.csv"), index=False)

    t8 = ""
    cj = os.path.join(a.task8_dir, "task8_chosen.json")
    cr = os.path.join(a.task8_dir, "task8_results.csv")
    if os.path.exists(cj) and os.path.exists(cr):
        fin = json.load(open(cj, encoding="utf-8"))["final"]
        res = pd.read_csv(cr)
        ratio_col, cfg_col = res.columns[0], res.columns[1]
        sel = res[(res[ratio_col] == fin["cost_ratio"]) & (res["split"] == "test")]
        t8 = "\nTask 8 (test split, FA:FR = {:g}):\n".format(fin["cost_ratio"])
        for _, rr in sel.iterrows():
            t8 += f"  {rr[cfg_col]:<28} cost {rr['cost']:>6.0f}  FA {rr['false_accept']:>3.0f}  " \
                  f"FR {rr['false_reject']:>3.0f}  oracle match {rr['agree']:.1%}\n"

    t200 = thr.iloc[0]
    lines = [
        f"TASK 9 - {n_img} images / {n} blocks (seed 0 test set, outputs = RTL, bit-exact)",
        "",
        "Accuracy:",
        *[f"  {r_['metric']:<32} {r_['value']:.4f}" if isinstance(r_['value'], float)
          else f"  {r_['metric']:<32} {r_['value']}" for _, r_ in acc.iterrows()],
        "",
        "Recall per class:",
        pcls.to_string(index=False, float_format=lambda v: f"{v:.3f}"),
        "",
        "End-to-end confusion matrix (rows = truth, columns = prediction):",
        cm.to_string(),
        "",
        "Gating:",
        f"  Pass 2 runs on {r:.1%} of blocks (truly defective: {np.mean(gt_def):.1%})",
        f"  MAC / block: {mac_g:.1f} (gating) vs {mac_ng} (always on) -> -{1 - mac_g / mac_ng:.1%}",
        f"  Classifier cycles / block: {cyc_g:.1f} vs {cyc_ng} -> -{1 - cyc_g / cyc_ng:.1%}",
        f"  The classifier is busy {cyc_g / CYC_FEAT:.2%} of the time (feature extraction takes {CYC_FEAT} cycles / block)",
        "  Gating lowers classifier activity but not latency (hidden behind feature extraction)",
        "",
        "Throughput:",
        thr.to_string(index=False, float_format=lambda v: f"{v:.3f}"),
        "",
        "PPA:",
        *[f"  {r_['item']:<44} {r_['value']}" for _, r_ in ppa.iterrows()],
        t8,
    ]
    txt = "\n".join(lines)
    with open(os.path.join(a.out_dir, "task9_summary.txt"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    print(txt)
    print(f"Saved: {a.out_dir}")


if __name__ == "__main__":
    main()
