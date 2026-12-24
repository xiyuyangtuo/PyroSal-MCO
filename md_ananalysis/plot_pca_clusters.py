import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# 图中同款柔和配色（不够时自动循环扩展）
PALETTE = [
    "#1f77b4",  # 蓝
    "#ff7f0e",  # 橙
    "#2ca02c",  # 绿
    "#d62728",  # 红
    "#9467bd",  # 紫
    "#8c564b",  # 棕
    "#e377c2",  # 粉
    "#7f7f7f",  # 灰
    "#bcbd22",  # 黄绿
    "#17becf",  # 青
]

# 1. 读取 cpptraj 生成的 pca_projection.dat 文件
# 数据列通常为: Frame, PC1, PC2, ...
data = np.loadtxt("pca_projection.dat", comments="#")
frames = data[:, 0].astype(int)
pc1 = data[:, 1]
pc2 = data[:, 2]
X = np.column_stack((pc1, pc2))

# 可选：如果存在能量文件（如两列: Frame Energy，或与 data 行数一致的一维能量），填入路径
ENERGY_FILE = None  # 例如: "energy.dat"


def load_energies(n_samples: int, energy_file: str | None):
    if energy_file is None:
        return None
    e_data = np.loadtxt(energy_file, comments="#")
    if e_data.ndim == 1 and len(e_data) == n_samples:
        return e_data
    if e_data.ndim == 2 and e_data.shape[1] >= 2:
        # 优先按 Frame 对齐；若行数相同且帧号不匹配则退回按行对齐
        e_map = dict(zip(e_data[:, 0].astype(int), e_data[:, 1]))
        if all(f in e_map for f in frames):
            return np.array([e_map[f] for f in frames], dtype=float)
        if len(e_data) == n_samples:
            return e_data[:, 1].astype(float)
    raise ValueError("无法解析能量文件，请检查列数或与帧号的对应关系。")


energies = load_energies(len(X), ENERGY_FILE)

# 2. 自动确定最优聚类数 k（使用轮廓系数）
k_min, k_max = 2, min(10, len(X) - 1)
best_k = k_min
best_score = -1.0
best_kmeans = None

for k in range(k_min, k_max + 1):
    km = KMeans(n_clusters=k, random_state=42, n_init=20)
    lbl = km.fit_predict(X)
    score = silhouette_score(X, lbl)
    if score > best_score:
        best_score = score
        best_k = k
        best_kmeans = km

labels = best_kmeans.labels_
centers = best_kmeans.cluster_centers_
print(f"自动选定聚类数 k = {best_k} (silhouette_score = {best_score:.4f})")

# 3. 计算每一构象“能量最低”的那一帧
# 若无能量文件，则用 kNN 局部密度最高（对应 2D FEL 最低自由能）作近似
if energies is None:
    tree = cKDTree(X)
    k_neighbors = max(5, min(30, len(X) // 50))
    dists, _ = tree.query(X, k=k_neighbors + 1)
    # 局部密度近似 -> 伪自由能 -ln(density)
    local_density = 1.0 / (np.mean(dists[:, 1:], axis=1) + 1e-12)
    pseudo_energy = -np.log(local_density)
    energy_source = "近似伪自由能 (-ln(kNN密度)，未提供能量文件)"
else:
    pseudo_energy = energies
    energy_source = f"真实能量 ({ENERGY_FILE})"

print(f"\n各构象代表帧（依据: {energy_source}）:")
rep_indices = []
for c in range(best_k):
    idx_in_cluster = np.where(labels == c)[0]
    best_local = idx_in_cluster[np.argmin(pseudo_energy[idx_in_cluster])]
    rep_indices.append(best_local)
    print(
        f"  Cluster {c}: Frame = {frames[best_local]}, "
        f"PC1 = {pc1[best_local]:.2f}, PC2 = {pc2[best_local]:.2f}, "
        f"Value = {pseudo_energy[best_local]:.4f}, "
        f"Count = {len(idx_in_cluster)}"
    )

# 4. 开始绘图（贴近目标图的白边散点 + 聚类中心）
plt.rcParams["font.family"] = "serif"
plt.figure(figsize=(9.5, 6), dpi=300)

for c in range(best_k):
    mask = labels == c
    color = PALETTE[c % len(PALETTE)]
    plt.scatter(
        pc1[mask],
        pc2[mask],
        c=color,
        s=24,
        alpha=0.92,
        edgecolors="white",
        linewidths=0.45,
        label=f"Cluster {c} (n={mask.sum()})",
    )

# 绘制聚类中心（黑底细描边或白描边黑心，按图内风格微调）
plt.scatter(
    centers[:, 0],
    centers[:, 1],
    c="white",
    marker="o",
    s=55,
    edgecolors="black",
    linewidths=1.1,
    zorder=6,
)

# 可选：标出每簇最低能量帧（红叉/星号，不需要可注释掉）
rep_indices = np.array(rep_indices)
plt.scatter(
    pc1[rep_indices],
    pc2[rep_indices],
    c="black",
    marker="*",
    s=95,
    edgecolors="white",
    linewidths=0.5,
    zorder=7,
    label="Lowest-energy frame",
)

# 5. 图表排版与美化
plt.xlabel("Principal Component 1", fontsize=12)
plt.ylabel("Principal Component 2", fontsize=12)
plt.title(
    f"PCA K-means Clustering (auto k={best_k})",
    fontsize=14,
    pad=12,
)
plt.legend(frameon=True, fontsize=9, loc="best")
plt.tight_layout()

plt.savefig("pca_kmeans_result.png", dpi=300)
print("\n聚类图已成功保存为 pca_kmeans_result.png！")
plt.show()
