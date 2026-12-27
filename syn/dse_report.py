import argparse
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

FEAT_NOW = 30003  # hw16q_feat cycles per block
FEAT_STREAM = 2500  # estimate with a line buffer


# cycles of one pass with np_ MAC lanes
def cyc(np_, kmax):
    g1 = 16 // np_
    l1 = g1 * (18 + np_)
    l2, k = 0, 0
    while k < kmax:
        lanes = min(np_, kmax - k)
        l2 += 18 + lanes
        k += np_
    return l1 + l2 + 3


def num(v):
    m = re.match(r"\s*(-?[0-9][0-9,]*\.?[0-9]*)", str(v))
    return float(m.group(1).replace(",", "")) if m else float("nan")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv", nargs="?", default="dse_results.csv")
    p.add_argument("--r2", type=float, default=0.567, help="share of blocks running Pass 2")
    p.add_argument("--fclk", type=float, default=100.0, help="clock in MHz, converts cycles to time")
    p.add_argument("--out", default="dse")
    a = p.parse_args()

    d = pd.read_csv(a.csv)
    rows = []
    for _, r in d.iterrows():
        n = int(r["np"])
        p1, p2 = cyc(n, 1), cyc(n, 6)
        avg = p1 + a.r2 * p2
        rows.append({
            "NP": n,
            "ALM": num(r["alm"]), "Registers": num(r["regs"]), "DSP": num(r["dsp"]),
            "Fmax (MHz)": num(r["fmax_mhz"]), "Setup slack (ns)": num(r["setup_slack_ns"]),
            "classifier ALM": num(r["cls_alm"]), "classifier DSP": num(r["cls_dsp"]),
            "Pass 1 (cycles)": p1, "Pass 1+2 (cycles)": p1 + p2, "Avg / block (cycles)": round(avg, 1),
            "200x200 image now (ms)": round((16 * max(FEAT_NOW, avg) + p1 + p2) / (a.fclk * 1e3), 3),
            "200x200 image if streaming (ms)": round((16 * max(FEAT_STREAM, avg) + p1 + p2) / (a.fclk * 1e3), 3),
        })
    t = pd.DataFrame(rows).sort_values("NP")
    t.to_csv(f"{a.out}_table.csv", index=False)
    pd.set_option("display.width", 200)
    print(t.to_string(index=False))

    base = t.iloc[0]
    print(f"\nCompared with NP = {int(base['NP'])}:")
    for _, r in t.iterrows():
        print(f"  NP = {int(r['NP']):2d}: classifier ALM x{r['classifier ALM'] / base['classifier ALM']:.2f}, "
              f"DSP {r['DSP']:.0f}, classifier cycles x{r['Avg / block (cycles)'] / base['Avg / block (cycles)']:.2f}, "
              f"time / image (now) x{r['200x200 image now (ms)'] / base['200x200 image now (ms)']:.3f}")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    x = t["NP"].astype(str)
    ax[0].bar(x, t["classifier ALM"], color="#4C72B0", label="ALM classifier_seq")
    ax[0].set_xlabel("MAC lanes (NP)"); ax[0].set_ylabel("ALM")
    ax2 = ax[0].twinx()
    ax2.plot(x, t["DSP"], "o-", color="#C44E52", label="DSP (whole design)")
    ax2.set_ylabel("DSP")
    ax[0].set_title("Area versus NP")
    h1, l1 = ax[0].get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax[0].legend(h1 + h2, l1 + l2, loc="upper left", frameon=False)
    ax[1].plot(x, t["Avg / block (cycles)"], "o-", color="#4C72B0", label="Classifier (average / block)")
    ax[1].axhline(FEAT_NOW, color="#555555", ls="--", label=f"hw16q_feat now ({FEAT_NOW})")
    ax[1].axhline(FEAT_STREAM, color="#55A868", ls=":", label=f"hw16q_feat streaming (~{FEAT_STREAM})")
    ax[1].set_yscale("log"); ax[1].set_xlabel("MAC lanes (NP)"); ax[1].set_ylabel("Cycles / block (log)")
    ax[1].set_title("The classifier is not the bottleneck")
    ax[1].legend(frameon=False, fontsize=9, loc="center right", bbox_to_anchor=(1.0, 0.78))
    for a_ in ax:
        a_.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)
    fig.tight_layout()
    fig.savefig(f"{a.out}_plot.png", dpi=160)
    print(f"\nSaved: {a.out}_table.csv, {a.out}_plot.png")


if __name__ == "__main__":
    main()
