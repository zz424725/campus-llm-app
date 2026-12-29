"""必做1: 逻辑回归 L2 网格搜索 + K-Means 轮廓系数搜索, 固定随机种子."""
import json
import os
import sys

import numpy as np

sys.path.append("ml")
import cluster as CL
import data as D
import supervised as SV

SEED = 42
os.makedirs("results", exist_ok=True)


def lr_grid_search(texts):
    X, y, _, _ = D.build_text_matrix(texts)
    tr, te = D.train_test_split(list(range(len(y))), 0.25, seed=7)
    Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]
    rows = []
    # 扩大 L2 范围，保证能看到先升后降趋势
    for lr in [0.2, 0.5]:
        for l2 in [0.0001, 0.001, 0.01, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 1.0, 10.0]:
            m = SV.LogisticRegression(lr=lr, l2=l2).fit(Xtr, ytr)
            p = m.predict(Xte)
            acc = float((yte == p).mean())
            f1s = []
            for c in set(yte):
                tp = int(((yte == c) & (p == c)).sum())
                fp = int(((yte != c) & (p == c)).sum())
                fn = int(((yte == c) & (p != c)).sum())
                f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
            rows.append({"lr": lr, "l2": l2, "accuracy": round(acc, 4),
                         "macro_f1": round(float(np.mean(f1s)), 4)})
    return rows


def kmeans_search(inter, n_users, n_items):
    R = D.build_matrix(inter, n_users, n_items)
    rows = []
    for k in range(2, 9):
        # 用多个随机种子重复初始化取最优
        sil_list = []
        for s in range(5):
            labels, C, inertia = CL.kmeans(R, k, seed=SEED + s)
            sil = CL.silhouette(R, labels)
            sil_list.append(sil)
        best_sil = float(max(sil_list))
        rows.append({"k": k, "best_silhouette": round(best_sil, 4),
                     "mean_silhouette": round(float(np.mean(sil_list)), 4)})
    return rows


def main():
    d = D.load_all("data")
    out = {
        "seed": SEED,
        "lr_grid": lr_grid_search(d["texts"]),
        "kmeans_grid": kmeans_search(d["inter"], len(d["users"]), len(d["items"])),
    }
    with open("results/exp1_grid_search.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("saved -> results/exp1_grid_search.json")


if __name__ == "__main__":
    main()