import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch

# ============================================================
# 1. Configuration
# ============================================================

INPUT_FILE = "dssp.dat"
OUTDIR = "DSSP_results_1-321"

# IMPORTANT:
# If 10000 frames cover 100 ns, the interval is approximately
# 0.01 ns/frame. Verify using cpptraj input and trajectory output.
TIME_PER_FRAME_NS = 0.01

# Residue range: None = all 963 residues
START_RES = 1
END_RES = 321

# Smooth proportion curves using a rolling window
SMOOTH_WINDOW = 100

DPI = 600

os.makedirs(OUTDIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 11,
    "axes.linewidth": 1.1,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 1.0,
    "ytick.major.width": 1.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42
})

# ============================================================
# 2. Read CPPTRAJ DSSP data
# ============================================================

data = pd.read_csv(
    INPUT_FILE,
    sep=r"\s+",
    comment="#",
    header=None
)

if data.shape[1] < 2:
    raise ValueError("Invalid DSSP data: insufficient columns.")

frames = pd.to_numeric(data.iloc[:, 0], errors="coerce")

if frames.isna().any():
    raise ValueError("Invalid frame numbers.")

ss = data.iloc[:, 1:].apply(
    pd.to_numeric, errors="coerce"
).to_numpy(dtype=float)

# Check DSSP values
valid_codes = np.array([0, 1, 2, 3, 4, 5, 6, 7])

observed = np.unique(ss[np.isfinite(ss)])

if not np.all(np.isin(observed, valid_codes)):
    raise ValueError(
        f"Unexpected DSSP codes: {observed}"
    )

n_frames, n_residues = ss.shape

time_ns = (
    frames.to_numpy() - frames.iloc[0]
) * TIME_PER_FRAME_NS

residue_numbers = np.arange(1, n_residues + 1)

print("=" * 55)
print("CPPTRAJ DSSP ANALYSIS")
print("=" * 55)
print("Frames:", n_frames)
print("Residues:", n_residues)
print("Time range:", time_ns[0], "-", time_ns[-1], "ns")
print("DSSP codes:", observed)

# ============================================================
# 3. Select residues
# ============================================================

mask = np.ones(n_residues, dtype=bool)

if START_RES is not None:
    mask &= residue_numbers >= START_RES

if END_RES is not None:
    mask &= residue_numbers <= END_RES

ss_selected = ss[:, mask]
selected_residues = residue_numbers[mask]

if ss_selected.shape[1] == 0:
    raise ValueError("No residues selected.")

# ============================================================
# 4. Define five major DSSP categories
# ============================================================

# 0 = Coil
# 1 = Beta structure (E + B)
# 2 = Helix (G + H + I)
# 3 = Turn
# 4 = Bend

category_mapping = {
    0: 0,
    1: 1,
    2: 1,
    3: 2,
    4: 2,
    5: 2,
    6: 3,
    7: 4
}

category_names = [
    "Coil",
    "β-Structure",
    "Helix (H/G/I)",
    "Turn",
    "Bend"
]

category_colors = [
    "#D9D9D9",
    "#F06449",
    "#00BFC4",
    "#F2C14E",
    "#8DA0CB"
]

category_matrix = np.vectorize(
    category_mapping.get
)(ss_selected).astype(int)

# ============================================================
# 5. Calculate structural proportions
# ============================================================

n_selected = ss_selected.shape[1]

proportions = {}

for category, name in enumerate(category_names):

    proportions[name] = (
        np.sum(category_matrix == category, axis=1)
        / n_selected * 100
    )

proportion_df = pd.DataFrame({
    "Frame": frames,
    "Time_ns": time_ns,
    **proportions
})

# Export CSV
proportion_df.to_csv(
    os.path.join(OUTDIR, "DSSP_proportions.csv"),
    index=False
)

# ============================================================
# 6. Calculate detailed structural proportions
# ============================================================

detail_groups = {
    "Coil": [0],
    "Parallel_beta": [1],
    "Antiparallel_beta": [2],
    "3_10_helix": [3],
    "Alpha_helix": [4],
    "Pi_helix": [5],
    "Turn": [6],
    "Bend": [7]
}

detail_data = {
    "Frame": frames,
    "Time_ns": time_ns
}

for name, codes in detail_groups.items():

    detail_data[name] = (
        np.isin(ss_selected, codes).sum(axis=1)
        / n_selected * 100
    )

detail_df = pd.DataFrame(detail_data)

detail_df.to_csv(
    os.path.join(OUTDIR, "DSSP_detailed_proportions.csv"),
    index=False
)

# ============================================================
# 7. Figure 1: DSSP timeline heatmap
# ============================================================

fig, ax = plt.subplots(figsize=(14, 8))

cmap = ListedColormap(category_colors)

norm = BoundaryNorm(
    np.arange(-0.5, 5.5, 1),
    cmap.N
)

# Time boundaries
if len(time_ns) > 1:
    dt = np.median(np.diff(time_ns))
else:
    dt = TIME_PER_FRAME_NS

time_edges = np.concatenate([
    [time_ns[0] - dt / 2],
    (time_ns[:-1] + time_ns[1:]) / 2,
    [time_ns[-1] + dt / 2]
])

residue_edges = np.arange(
    selected_residues[0] - 0.5,
    selected_residues[-1] + 1.5
)

# Transpose: residues x frames
mesh = ax.pcolormesh(
    time_edges,
    residue_edges,
    category_matrix.T,
    cmap=cmap,
    norm=norm,
    shading="flat",
    rasterized=True
)

ax.set_xlabel("Time (ns)", fontsize=13)
ax.set_ylabel("Residue Number", fontsize=13)

ax.set_xlim(time_edges[0], time_edges[-1])
ax.set_ylim(residue_edges[0], residue_edges[-1])

ax.set_xticks(
    np.linspace(time_ns.min(), time_ns.max(), 6)
)

step = max(1, len(selected_residues) // 15)

ax.set_yticks(
    selected_residues[::step]
)

legend_handles = [
    Patch(facecolor=category_colors[i],
          label=category_names[i])
    for i in range(len(category_names))
]

ax.legend(
    handles=legend_handles,
    loc="upper center",
    bbox_to_anchor=(0.5, -0.10),
    ncol=5,
    frameon=False
)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()

fig.savefig(
    os.path.join(OUTDIR, "DSSP_timeline.png"),
    dpi=DPI,
    bbox_inches="tight"
)

fig.savefig(
    os.path.join(OUTDIR, "DSSP_timeline.pdf"),
    bbox_inches="tight"
)

plt.close(fig)

# ============================================================
# 8. Figure 2: Structural proportion vs time
# ============================================================

fig, ax = plt.subplots(figsize=(10, 5.5))

for name, color in zip(
    category_names,
    category_colors
):

    values = proportion_df[name]

    ax.plot(
        time_ns,
        values,
        color=color,
        linewidth=0.8,
        alpha=0.22
    )

    smoothed = values.rolling(
        window=SMOOTH_WINDOW,
        min_periods=1,
        center=True
    ).mean()

    ax.plot(
        time_ns,
        smoothed,
        color=color,
        linewidth=2.0,
        label=name
    )

ax.set_xlabel("Time (ns)", fontsize=13)
ax.set_ylabel("Structural content (%)", fontsize=13)

ax.set_xlim(time_ns.min(), time_ns.max())
ax.set_ylim(0, 100)

ax.legend(
    frameon=False,
    ncol=2,
    loc="best"
)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.grid(
    axis="y",
    linestyle="--",
    linewidth=0.5,
    alpha=0.3
)

plt.tight_layout()

fig.savefig(
    os.path.join(OUTDIR, "DSSP_content.png"),
    dpi=DPI,
    bbox_inches="tight"
)

fig.savefig(
    os.path.join(OUTDIR, "DSSP_content.pdf"),
    bbox_inches="tight"
)

plt.close(fig)

# ============================================================
# 9. Figure 3: Stacked area plot
# ============================================================

fig, ax = plt.subplots(figsize=(10, 5.5))

ax.stackplot(
    time_ns,
    *[
        proportion_df[name].to_numpy()
        for name in category_names
    ],
    labels=category_names,
    colors=category_colors,
    alpha=0.9
)

ax.set_xlabel("Time (ns)", fontsize=13)
ax.set_ylabel("Structural content (%)", fontsize=13)

ax.set_xlim(time_ns.min(), time_ns.max())
ax.set_ylim(0, 100)

ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.13),
    ncol=5,
    frameon=False
)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()

fig.savefig(
    os.path.join(OUTDIR, "DSSP_stacked.png"),
    dpi=DPI,
    bbox_inches="tight"
)

fig.savefig(
    os.path.join(OUTDIR, "DSSP_stacked.pdf"),
    bbox_inches="tight"
)

plt.close(fig)

# ============================================================
# 10. Figure 4: Alpha helix and beta structure specifically
# ============================================================

fig, ax = plt.subplots(figsize=(10, 5))

ax.plot(
    time_ns,
    detail_df["Alpha_helix"],
    label="α-Helix",
    linewidth=1.8
)

ax.plot(
    time_ns,
    detail_df["Parallel_beta"]
    + detail_df["Antiparallel_beta"],
    label="β-Structure",
    linewidth=1.8
)

ax.plot(
    time_ns,
    detail_df["3_10_helix"]
    + detail_df["Pi_helix"],
    label="Other helices",
    linewidth=1.8
)

ax.set_xlabel("Time (ns)")
ax.set_ylabel("Structural content (%)")
ax.set_ylim(0, 100)

ax.legend(frameon=False)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()

fig.savefig(
    os.path.join(OUTDIR, "DSSP_helix_beta.png"),
    dpi=DPI,
    bbox_inches="tight"
)

fig.savefig(
    os.path.join(OUTDIR, "DSSP_helix_beta.pdf"),
    bbox_inches="tight"
)

plt.close(fig)

# ============================================================
# 11. Summary statistics
# ============================================================

summary = proportion_df[category_names].agg(
    ["mean", "std", "min", "max"]
)

summary.to_csv(
    os.path.join(OUTDIR, "DSSP_summary.csv")
)

print("\n========== Average DSSP Content ==========")
print(summary.round(2))

print("\nAll results saved in:", OUTDIR)

# ============================================================
# 新增：输出热图对应的原始DSSP编码表（和DSSP_timeline.png一一对应）
# 行：帧；列：残基210,211,...,250；值：0~4分类编码
# ============================================================
timeline_df = pd.DataFrame(
    category_matrix,
    columns = [f"Res_{r}" for r in selected_residues]
)
timeline_df.insert(0, "Frame", frames.to_numpy())
timeline_df.insert(1, "Time_ns", time_ns)
timeline_df.to_csv(
    os.path.join(OUTDIR, "DSSP_timeline_raw.csv"),
    index=False
)
print("✅ DSSP_timeline_raw.csv saved (matches heatmap)")

# ============================================================
# 新增：每个残基的二级结构占有率（重点！对接你能量最小帧对比）
# ============================================================
# 先还原原始细分编码 ss_selected（0~7 cpptraj dssp原始码）
occ_data = []
for idx, r in enumerate(selected_residues):
    arr = ss_selected[:, idx]
    n_total = len(arr)
    # 原始DSSP定义：H=4, G=3, I=5 归为Helix；E=1,B=2归为Beta
    occ_H = np.sum(np.isin(arr, [3,4,5])) / n_total
    occ_E = np.sum(np.isin(arr, [1,2])) / n_total
    occ_Coil = np.sum(arr == 0) / n_total
    occ_Turn = np.sum(arr == 6) / n_total
    occ_Bend = np.sum(arr == 7) / n_total
    occ_data.append({
        "resid": r,
        "H_occ": occ_H,
        "E_occ": occ_E,
        "Coil_occ": occ_Coil,
        "Turn_occ": occ_Turn,
        "Bend_occ": occ_Bend
    })
occ_df = pd.DataFrame(occ_data)
occ_df.to_csv(
    os.path.join(OUTDIR, "ss_occupancy_per_residue.csv"),
    index=False
)
print("✅ ss_occupancy_per_residue.csv saved (for comparing with min-energy snapshot)")
