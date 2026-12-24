from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ================= 1. 读取数据 =================
file_path = "T1_coordination.dat"

with open(file_path, "r") as f:
    header_line = ""
    for line in f:
        if line.strip().startswith("#Frame"):
            header_line = line.strip().lstrip("#").split()
            break

df = pd.read_csv(
    file_path,
    sep=r"\s+",
    comment="#",
    names=header_line if header_line else None,
)

dist_cols = [c for c in df.columns if "frame" not in c.lower()]
data_list = [df[col].dropna().values for col in dist_cols]

# ================= 2. 配色与样式设置 =================
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#222222"
plt.rcParams["axes.linewidth"] = 1.0

base_colors = [
    "#F44336",  # 红
    "#1E78D8",  # 蓝
    "#3AA667",  # 绿
    "#A879DF",  # 紫
]
colors = [base_colors[i % len(base_colors)] for i in range(len(dist_cols))]

# ================= 3. 构建上下联动布局 =================
fig = plt.figure(figsize=(6.4, 4.5), dpi=300)
gs = GridSpec(
    2, 1,
    height_ratios=[0.9, 2.8],
    hspace=0.03,
    left=0.13, right=0.72, top=0.92, bottom=0.13
)

ax_box = fig.add_subplot(gs[0])
ax_hist = fig.add_subplot(gs[1], sharex=ax_box)

x_min = min(arr.min() for arr in data_list)
x_max = max(arr.max() for arr in data_list)
margin = (x_max - x_min) * 0.05 if x_max > x_min else 0.5
xlim = (max(0.0, x_min - margin), x_max + margin)

# --- 上方水平箱线图（紧凑） ---
n_groups = len(dist_cols)
y_positions = np.arange(n_groups)[::-1] * 0.85   # 稍微压缩间距

for idx, (arr, col, col_color) in enumerate(zip(data_list, dist_cols, colors)):
    y_pos = y_positions[idx]
    ax_box.boxplot(
        arr,
        positions=[y_pos],
        vert=False,
        widths=0.48,
        patch_artist=True,
        showfliers=True,
        flierprops=dict(
            marker="o",
            markerfacecolor=col_color,
            markeredgecolor="none",
            markersize=2.0,
            alpha=0.65,
        ),
        boxprops=dict(
            facecolor=col_color,
            edgecolor=col_color,
            alpha=0.30,
            linewidth=1.0,
        ),
        medianprops=dict(color=col_color, linewidth=1.5),
        whiskerprops=dict(color=col_color, linewidth=1.0),
        capprops=dict(color=col_color, linewidth=1.0),
    )

ax_box.set_yticks([])
ax_box.set_ylim(-0.55, n_groups * 0.85 - 0.25)
for spine in ["top", "right", "left", "bottom"]:
    ax_box.spines[spine].set_visible(False)
ax_box.tick_params(
    axis="x", which="both", bottom=False, top=False, labelbottom=False
)

# --- 下方细腻重叠直方图（关键：更细 bin + 无描边） ---
bin_width = 0.008          # 更细，大幅降低锯齿感
n_bins = int(np.clip((xlim[1] - xlim[0]) / bin_width, 120, 400))
bins = np.linspace(xlim[0], xlim[1], n_bins)

for arr, col in zip(data_list, colors):
    ax_hist.hist(
        arr,
        bins=bins,
        color=col,
        edgecolor="none",      # 彻底去掉柱子边框
        linewidth=0,
        alpha=0.48,            # 重叠混色自然
        histtype="stepfilled",
    )

ax_hist.set_xlim(xlim)
ax_hist.set_xlabel("Distance (Å)", fontsize=11.5, labelpad=5)
ax_hist.set_ylabel("Count", fontsize=11.5, labelpad=5)
ax_hist.spines["top"].set_visible(False)
ax_hist.spines["right"].set_visible(False)
ax_hist.tick_params(axis="both", labelsize=10)

# ================= 4. 右侧图例 =================
legend_handles = [
    Line2D(
        [0], [0],
        marker="s",
        color="w",
        label=col,
        markerfacecolor=c,
        markersize=7.5,
    )
    for col, c in zip(dist_cols, colors)
]

ax_box.legend(
    handles=legend_handles,
    title="Residues",
    title_fontsize=10.5,
    fontsize=9.5,
    frameon=False,
    loc="center left",
    bbox_to_anchor=(1.02, -0.85),
    handletextpad=0.5,
    labelspacing=0.42,
)

plt.savefig("cu_distance_dist_box.png", dpi=300, bbox_inches="tight")
plt.savefig("cu_distance_dist_box.pdf", bbox_inches="tight")
plt.show()