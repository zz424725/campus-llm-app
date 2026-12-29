"""画必做1的曲线: 逻辑回归 L2 曲线 + K-Means 轮廓系数曲线."""
import json
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

with open("results/exp1_grid_search.json", encoding="utf-8") as f:
    data = json.load(f)

fig, axes = plt.subplots(1, 2, figsize=(11, 4))

# 左图: LR L2 曲线
for lr in [0.2, 0.5]:
    rows = [r for r in data["lr_grid"] if r["lr"] == lr]
    xs = [r["l2"] for r in rows]
    ys = [r["macro_f1"] for r in rows]
    axes[0].plot(xs, ys, marker="o", label=f"lr={lr}")
axes[0].set_xscale("log")
axes[0].xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:g}"))
axes[0].set_xlabel("L2 正则系数")
axes[0].set_ylabel("Macro-F1")
axes[0].set_title("逻辑回归 L2 搜索曲线")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# 右图: K-Means 轮廓系数曲线
ks = [r["k"] for r in data["kmeans_grid"]]
best_sil = [r["best_silhouette"] for r in data["kmeans_grid"]]
mean_sil = [r["mean_silhouette"] for r in data["kmeans_grid"]]
axes[1].plot(ks, best_sil, marker="o", label="best_silhouette")
axes[1].plot(ks, mean_sil, marker="s", linestyle="--", label="mean_silhouette")
axes[1].set_xlabel("k")
axes[1].set_ylabel("轮廓系数")
axes[1].set_title("K-Means 轮廓系数随 k 变化")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("results/exp1_curves.png", dpi=300)
print("saved -> results/exp1_curves.png")