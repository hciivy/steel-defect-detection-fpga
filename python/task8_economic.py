import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from task3_baseline_svm_rf import CLASS_NAMES, split_by_image
from task4b_hw_fixed_features import LBPC, lod

GRID, BLK, IMG = 4, 50, 200

DEFAULT_CONFIG = {
    "_note": "Sheet level rule, reject_score = median oracle score, FA:FR = 3:1",
    "severity": {"crazing": 1, "inclusion": 3, "patches": 2, "pitted_surface": 2,
                 "rolled-in_scale": 2, "scratches": 3},
    "severity_unknown": "max",
    "center_frac": 0.5,
    "w_center": 2.0,
    "w_border": 1.0,
    "reject_score": 28.0,
    "cost_false_accept": 3.0,
    "cost_false_reject": 1.0,
}


def build_x(df, fb):
    lodv = np.vectorize(lambda v: lod(int(v), fb) if v > 0 else 0, otypes=[object])
    a3 = df["A3"].to_numpy(np.int64)
    cols = [df["S1"].to_numpy(np.int64), lodv(df["A2"].to_numpy(np.int64)),
            np.sign(a3) * lodv(np.abs(a3)).astype(np.int64), lodv(df["A4"].to_numpy(np.int64))]
    cols += [df[c].to_numpy(np.int64) for c in LBPC]
    cols += [lodv(df["GX"].to_numpy(np.int64)), lodv(df["GY"].to_numpy(np.int64))]
    return np.column_stack([np.asarray(c, dtype=np.int64) for c in cols])


def mlp_int(X, q):
    c = np.asarray(q["c_offset_per_input"], np.int64)
    lsh = q["E"] - np.asarray(q["e_per_input"], np.int64)
    W1 = np.asarray(q["W1q"], np.int64) << lsh[:, None]
    acc = (X - c) @ W1 + np.asarray(q["b1q"], np.int64)
    sh = q["relu_shift_sh"]
    h = np.minimum((np.maximum(acc, 0) + ((1 << sh) >> 1)) >> sh, (1 << q["abits"]) - 1)
    return h @ np.asarray(q["W2q"], np.int64) + np.asarray(q["b2q"], np.int64)


# integer outputs identical to the RTL
def hw_outputs(X, g):
    o1 = mlp_int(X, g["pass1"])[:, 0]
    o2 = mlp_int(X, g["pass2"])
    srt = np.sort(o2, axis=1)
    cls = np.asarray(g["pass2"]["classes"])[o2.argmax(1)]
    return o1, o2, cls, srt[:, -1] - srt[:, -2]


# central blocks weigh more than border blocks
def position_weight(block_idx, cfg):
    r, c = np.divmod(np.asarray(block_idx), GRID)
    cy, cx = r * BLK + BLK / 2, c * BLK + BLK / 2
    lo, hi = IMG * (1 - cfg["center_frac"]) / 2, IMG * (1 + cfg["center_frac"]) / 2
    inside = (cy >= lo) & (cy <= hi) & (cx >= lo) & (cx <= hi)
    return np.where(inside, cfg["w_center"], cfg["w_border"])


def sev_table(cfg):
    sev = np.array([cfg["severity"][n] for n in CLASS_NAMES], float)
    unk = sev.max() if cfg["severity_unknown"] == "max" else float(cfg["severity_unknown"])
    return sev, unk


# sheet score = sum of severity x position weight
def sheet_decision(img_id, is_def, cls, sure, posw, cfg, reject_score=None):
    sev, unk = sev_table(cfg)
    s = np.where(sure, sev[np.clip(cls, 0, len(sev) - 1)], unk)
    score = pd.Series(np.where(is_def, s * posw, 0.0)).groupby(img_id).sum()
    rs = cfg["reject_score"] if reject_score is None else reject_score
    return (score >= rs).astype(int), score


def evaluate(blocks, t1, t2, cfg, oracle, srs=None):
    is_def = blocks["o1"].values >= t1
    sure = blocks["margin2"].values >= t2
    srs = cfg["reject_score"] if srs is None else srs
    dec, score = sheet_decision(blocks["image_id"].values, is_def, blocks["cls"].values, sure, blocks["posw"].values, cfg,
                                srs)
    o = oracle.loc[dec.index]
    fa = int(((dec == 0) & (o == 1)).sum())
    fr = int(((dec == 1) & (o == 0)).sum())
    return {"t1": int(t1), "t2": int(t2), "sys_rs": float(srs), "flag_rate": float(is_def.mean()), "cost": fa * cfg["cost_false_accept"] + fr * cfg["cost_false_reject"],
            "false_accept": fa, "false_reject": fr, "n_img": len(dec),
            "agree": float((dec == o).mean()), "reject_rate": float(dec.mean())}, dec, score


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features-csv", default=os.path.join("outputs", "block_features_ext.csv"))
    p.add_argument("--int-csv", default=os.path.join("outputs", "task4b", "hw_features_int.csv"))
    p.add_argument("--golden-json", default=os.path.join("outputs", "task4c", "golden", "mlp_q_seed0.json"))
    p.add_argument("--rtl-dir", default=os.path.join("..", "mem"))
    p.add_argument("--out-dir", default=os.path.join("outputs", "task8"))
    p.add_argument("--config", default=None)
    p.add_argument("--write-config", action="store_true")
    p.add_argument("--seed", type=int, default=0, help="split seed, must match the golden seed")
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--n-grid", type=int, default=25, help="threshold levels per axis when tuning")
    p.add_argument("--cost-ratios", type=float, nargs="+", default=[1, 3, 10],
                   help="FA:FR cost ratios to sweep (FR = 1)")
    p.add_argument("--t1-band", type=float, default=0.10,
                   help="B: largest allowed change of the Pass 1 flag rate against the RTL default (0.10 = 10 points)")
    a = p.parse_args()

    if a.write_config:
        with open("task8_config.json", "w", encoding="utf-8") as f:
            json.dump(DEFAULT_CONFIG, f, indent=1, ensure_ascii=False)
        print("Wrote task8_config.json (sample values). Edit it and rerun with --config task8_config.json")
        return
    cfg = dict(DEFAULT_CONFIG)
    if a.config:
        with open(a.config, encoding="utf-8") as f:
            cfg.update(json.load(f))
    else:
        print("[warning] using the built-in sample config (--write-config creates an editable file)")
    os.makedirs(a.out_dir, exist_ok=True)

    with open(a.golden_json, encoding="utf-8") as f:
        g = json.load(f)
    df = pd.read_csv(a.features_csv).merge(pd.read_csv(a.int_csv), on=["image_id", "block_idx"], how="inner")
    df = df.reset_index(drop=True)
    _, test = split_by_image(df, a.test_size, a.seed)

    X = build_x(test, g["lod_fb"])
    o1, o2, cls, margin2 = hw_outputs(X, g)
    blocks = pd.DataFrame({"image_id": test["image_id"], "block_idx": test["block_idx"], "o1": o1, "cls": cls,
                           "margin2": margin2, "gt_def": test["binary_label"].values,
                           "gt_cls": test["class_id"].values})
    for k in range(o2.shape[1]):
        blocks[f"o2_{k}"] = o2[:, k]
    blocks["posw"] = position_weight(blocks["block_idx"], cfg)

    tvf = os.path.join(a.rtl_dir, "tv_final.mem"), os.path.join(a.rtl_dir, "tv_info.txt")
    if all(os.path.exists(f) for f in tvf):
        with open(tvf[1], encoding="utf-8") as f:
            ln = f.read().splitlines()
        keys = [l.split(" ", 1)[1] for l in ln[ln.index("vector b <-> block:") + 1:] if l.strip()]
        with open(tvf[0]) as f:
            fin = [int(l, 16) - 16 if int(l, 16) >= 8 else int(l, 16) for l in f.read().split()]
        mine = dict(zip(blocks["image_id"] + "#" + blocks["block_idx"].astype(str),
                        np.where(blocks["o1"] > 0, blocks["cls"], -1)))
        bad = sum(mine.get(k) != v for k, v in zip(keys, fin))
        print(f"Check against tv_final.mem (RTL golden): {len(keys)} blocks, {bad} mismatches")
        if bad:
            raise SystemExit("Outputs do not match the RTL golden, check the seed and files")

    sev, _ = sev_table(cfg)
    # oracle: same rule on the ground truth
    gt_s = np.where(blocks["gt_def"] == 1, sev[np.clip(blocks["gt_cls"], 0, 5)] * blocks["posw"], 0.0)
    oscore = pd.Series(gt_s).groupby(blocks["image_id"].values).sum()
    oracle = (oscore >= cfg["reject_score"]).astype(int)

    img_cls = oracle.index.str.rsplit("_", n=1).str[0]
    # split by image: validation for tuning, test for reporting
    val_ids, tst_ids = train_test_split(oracle.index, test_size=0.5, random_state=a.seed, stratify=img_cls)
    bv = blocks[blocks["image_id"].isin(val_ids)]
    bt = blocks[blocks["image_id"].isin(tst_ids)]
    print(f"{len(oracle)} seed {a.seed} test images -> validation {len(val_ids)}, test {len(tst_ids)} | "
          f"oracle REJECT: {oracle.mean():.1%}")
    q = np.percentile(oscore, [10, 25, 50, 75, 90])
    print("Oracle score per image (p10 p25 p50 p75 p90): " + " ".join(f"{v:.1f}" for v in q)
          + f" | reject_score = {cfg['reject_score']}")
    if oracle.nunique() < 2:
        print("[warning] the oracle gives a single decision, tuning is meaningless. NEU-DET has no clean sheets: "
              "choose reject_score/severity so that some sheets are ACCEPT.")

    t1s = np.unique(np.r_[1, np.quantile(bv["o1"], np.linspace(0.02, 0.98, a.n_grid)).astype(np.int64)])
    pos = bv["o1"] >= 1
    m2 = bv.loc[pos, "margin2"] if pos.any() else bv["margin2"]
    t2s = np.unique(np.r_[0, np.quantile(m2, np.linspace(0.0, 0.9, a.n_grid)).astype(np.int64)])
    rs0 = cfg["reject_score"]
    gA = pd.DataFrame([evaluate(bv, t1, t2, cfg, oracle)[0] for t1 in t1s for t2 in t2s])
    base_rate = float(pos.mean())
    t1b = [t for t in t1s if abs(float((bv["o1"] >= t).mean()) - base_rate) <= a.t1_band]
    gB = []
    for t1 in t1b:
        for t2 in t2s:
            _, _, sc = evaluate(bv, t1, t2, cfg, oracle)
            cands = np.unique(np.r_[rs0, np.quantile(sc.values, np.linspace(0.02, 0.98, 2 * a.n_grid))])
            gB += [evaluate(bv, t1, t2, cfg, oracle, rs)[0] for rs in cands]
    gB = pd.DataFrame(gB)
    pd.concat([gA.assign(tune="A"), gB.assign(tune="B")]).to_csv(
        os.path.join(a.out_dir, "tune_grid_validation.csv"), index=False)

    def pick(g, cfa, cfr):
        g = g.assign(cost=g["false_accept"] * cfa + g["false_reject"] * cfr,
                     dist=(g["t1"] - 1).abs() + g["t2"].abs() + (g["sys_rs"] - rs0).abs())
        return g.sort_values(["cost", "false_accept", "dist"]).iloc[0]

    def baseline(b, reject):
        o = oracle.loc[b["image_id"].unique()]
        fa = 0 if reject else int(o.sum())
        fr = int((o == 0).sum()) if reject else 0
        return {"false_accept": fa, "false_reject": fr, "n_img": len(o), "agree": float((o == reject).mean()),
                "reject_rate": float(reject), "flag_rate": np.nan, "t1": np.nan, "t2": np.nan, "sys_rs": np.nan}

    ratios = sorted(set(a.cost_ratios) | {cfg["cost_false_accept"] / cfg["cost_false_reject"]})
    rows, chosen = [], {}
    for ratio in ratios:
        cfa, cfr = float(ratio), 1.0
        bA, bB = pick(gA, cfa, cfr), pick(gB, cfa, cfr)
        chosen[ratio] = {"A": {k: float(bA[k]) for k in ("t1", "t2", "sys_rs")},
                         "B": {k: float(bB[k]) for k in ("t1", "t2", "sys_rs")}}
        confs = [("RTL default", (1, 0, rs0)), ("A: tune t1,t2", (bA["t1"], bA["t2"], rs0)),
                 ("B: + sys_rs", (bB["t1"], bB["t2"], bB["sys_rs"])),
                 ("reject all", "rej"), ("accept all", "acc")]
        for name, c in confs:
            for split, b in [("validation", bv), ("test", bt)]:
                if isinstance(c, str):
                    r = baseline(b, c == "rej")
                else:
                    r, dec, score = evaluate(b, c[0], c[1], cfg, oracle, c[2])
                r["cost"] = r["false_accept"] * cfa + r["false_reject"] * cfr
                rows.append({"fa_fr_ratio": ratio, "config": name, "split": split, **r})
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(a.out_dir, "task8_results.csv"), index=False)

    r_main = cfg["cost_false_accept"] / cfg["cost_false_reject"]
    # pick the configuration on validation only
    v = res[(res["fa_fr_ratio"] == r_main) & (res["split"] == "validation") & res["config"].str.match("[AB]:")]
    final_name = v.sort_values("cost").iloc[0]["config"]
    fk = "A" if final_name.startswith("A") else "B"
    fc = chosen[r_main][fk]
    rfin, dec, score = evaluate(bt, fc["t1"], fc["t2"], cfg, oracle, fc["sys_rs"])
    pd.DataFrame({"image_id": dec.index, "decision": np.where(dec == 1, "REJECT", "ACCEPT"), "score": score.values,
                  "oracle": np.where(oracle.loc[dec.index] == 1, "REJECT", "ACCEPT")}).to_csv(
        os.path.join(a.out_dir, "decisions_test.csv"), index=False)
    blocks.to_csv(os.path.join(a.out_dir, "block_outputs.csv"), index=False)
    with open(os.path.join(a.out_dir, "task8_chosen.json"), "w", encoding="utf-8") as f:
        json.dump({"final": {"cost_ratio": r_main, "config": final_name, **fc},
                   "chosen_by_cost_ratio": {f"{k:g}": v for k, v in chosen.items()}, "t1_band": a.t1_band,
                   "config": cfg, "note": "thresholds in integer logit units of the current quantization (W8A8, FB=4)"},
                  f, indent=1, ensure_ascii=False)

    print(f"\nPass 1 flags {base_rate:.1%} of blocks by default, B keeps t1 within +-{a.t1_band:.0%} of that rate")
    for ratio in ratios:
        cA, cB = chosen[ratio]["A"], chosen[ratio]["B"]
        print(f"\nFA:FR cost ratio = {ratio:g}:1")
        print(f"A: t1 = {cA['t1']:.0f}, t2 = {cA['t2']:.0f} | B: t1 = {cB['t1']:.0f}, t2 = {cB['t2']:.0f}, "
              f"system score threshold = {cB['sys_rs']:.1f} (oracle {rs0:g})")
        print(f"{'config':<16}{'split':<12}{'cost':>9}{'FA':>5}{'FR':>5}{'oracle match':>13}{'reject rate':>14}"
              f"{'flagged':>10}")
        for _, r in res[res["fa_fr_ratio"] == ratio].iterrows():
            fl = "-" if pd.isna(r["flag_rate"]) else f"{r['flag_rate']:.1%}"
            print(f"{r['config']:<16}{r['split']:<12}{r['cost']:>9.1f}{r['false_accept']:>5}{r['false_reject']:>5}"
                  f"{r['agree']:>13.1%}{r['reject_rate']:>14.1%}{fl:>10}")
    print(f"\nFINAL CONFIGURATION (FA:FR = {r_main:g}:1, chosen on validation): {final_name} | t1 = {fc['t1']:.0f}, "
          f"t2 = {fc['t2']:.0f}, score threshold = {fc['sys_rs']:.1f} | test: cost {rfin['cost']:.0f}, "
          f"FA {rfin['false_accept']}, FR {rfin['false_reject']}, oracle match {rfin['agree']:.1%}")
    print(f"\nSaved: {a.out_dir} (task8_results.csv, decisions_test.csv, block_outputs.csv, "
          f"tune_grid_validation.csv, task8_chosen.json)")

if __name__ == "__main__":
    main()
