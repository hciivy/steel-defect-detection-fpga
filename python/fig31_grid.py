import os
import sys
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

FONT = "Liberation Serif"
plt.rcParams.update({"font.family": FONT, "font.size": 11})
CM = 1 / 2.54
B = 50
scr = np.array(Image.open(sys.argv[1]).convert("L"))


# the last block is shifted back to the edge
def origins(n):
    k = -(-n // B)
    return [min(b * B, n - B) for b in range(k)]


big = np.full((310, 520), 225, dtype=np.uint8)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5 * CM, 6.4 * CM), gridspec_kw={"width_ratios": [200, 520]})
GRID = "#FFD400"
GRID_B = "#3E6FB0"
OV = "#E8590C"


def draw(ax, img, W, H, grid=GRID):
    ax.imshow(img, cmap="gray", vmin=0, vmax=255, extent=(0, W, H, 0), interpolation="nearest")
    xs, ys = origins(W), origins(H)
    last_x, last_y = xs[-1], ys[-1]
    # shade the overlap
    if last_x % B:
        ax.add_patch(Rectangle((last_x, 0), (xs[-2] + B) - last_x, H, color=OV, alpha=0.45, lw=0))
    if last_y % B:
        ax.add_patch(Rectangle((0, last_y), W, (ys[-2] + B) - last_y, color=OV, alpha=0.45, lw=0))
    for x in xs:
        for y in ys:
            shifted = (x % B) or (y % B)
            ax.add_patch(Rectangle((x, y), B, B, fill=False, ec=OV if shifted else grid,
                                   lw=1.3 if shifted else 0.9, ls="--" if shifted else "-"))
    ax.set_xlim(0, W); ax.set_ylim(H, 0)
    ax.set_xticks(range(0, W + 1, 100)); ax.set_yticks(range(0, H + 1, 100))
    ax.tick_params(labelsize=9, length=2)
    return xs, ys


draw(ax1, scr, 200, 200)
xs, ys = draw(ax2, big, 520, 310, grid=GRID_B)
ax1.set_xlabel("(a) NEU-DET image 200×200,\n4×4 grid", fontsize=11, labelpad=6)
ax2.set_xlabel("(b) arbitrary image 520×310,\n11×7 grid", fontsize=11, labelpad=6)

ax2.annotate("30 px overlap", xy=(485, 0), xytext=(485, -22), fontsize=9, color=OV, ha="center", va="bottom",
             annotation_clip=False, arrowprops=dict(arrowstyle="-|>", color=OV, lw=1.0))
ax2.annotate("40 px\noverlap", xy=(520, 280), xytext=(545, 280), fontsize=9, color=OV, ha="left", va="center",
             annotation_clip=False, arrowprops=dict(arrowstyle="-|>", color=OV, lw=1.0))
fig.tight_layout(w_pad=1.2)
os.makedirs("out", exist_ok=True)
fig.savefig("out/block_grid.png", dpi=300)
print("cols", xs, "\nrows", ys)
