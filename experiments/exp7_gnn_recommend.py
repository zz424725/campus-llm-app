"""选做4: 图神经网络推荐模型简化版 (LightGCN 二跳图传播, 纯 numpy)."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ml"))
import data as D
import recommend as RC

os.makedirs("results", exist_ok=True)
SEED = 42


def normalize_bipartite(R):
    """二部图对称归一化: D_u^-0.5 R D_i^-0.5."""
    du = 1.0 / np.sqrt(R.sum(axis=1, keepdims=True) + 1e-9)
    di = 1.0 / np.sqrt(R.sum(axis=0, keepdims=True) + 1e-9)
    return du * R * di


def normalize_square(W):
    """方阵(社交图)对称归一化: D^-0.5 W D^-0.5."""
    deg = W.sum(axis=1, keepdims=True)
    d_inv = 1.0 / np.sqrt(deg + 1e-9)
    return d_inv * W * d_inv.T


class LightGCNLite:
    """极简 LightGCN: 二部图 + 社交图多跳聚合后算用户-物品得分."""

    def __init__(self, k_layers=2, beta=0.3):
        self.k_layers = k_layers
        self.beta = beta

    def fit(self, R, W=None):
        self.R_ = (R > 0).astype(np.float32)
        self.W_ = W if W is not None else np.zeros((R.shape[0], R.shape[0]), dtype=np.float32)
        # 二部图归一化 (320, 60)
        self.P_ = normalize_bipartite(self.R_)
        # 社交图归一化 (320, 320)
        self.Wn_ = normalize_square(self.W_) if self.W_.sum() > 0 else None
        return self

    def score(self, R):
        # 用户-用户二跳传播矩阵 (320, 320)
        UU = self.P_ @ self.P_.T
        S = self.R_.copy()
        for _ in range(self.k_layers):
            S = UU @ S
        # 社交图聚合
        if self.Wn_ is not None:
            S = S + self.beta * (self.Wn_ @ S)
        return S


def main():
    d = D.load_all("data")
    users, items = d["users"], d["items"]
    R = D.build_matrix(d["inter"], len(users), len(items))
    W = np.zeros((len(users), len(users)), dtype=np.float32)
    for a, b, w in D.social_edges(d["social"], len(users)):
        W[a, b] = W[b, a] = w

    rng = np.random.default_rng(SEED)
    Rtr, Rte = np.zeros_like(R), np.zeros_like(R)
    for i in range(R.shape[0]):
        idx = np.where(R[i] > 0)[0]
        if len(idx) < 2:
            Rtr[i, idx] = R[i, idx]
            continue
        rng.shuffle(idx)
        cut = max(1, int(len(idx) * 0.2))
        Rte[i, idx[:cut]] = 1.0
        Rtr[i, idx[cut:]] = 1.0

    models = [
        ("popularity", RC.Popularity().fit(Rtr)),
        ("itemknn", RC.ItemKNN(topk=30).fit(Rtr)),
        ("lightgcn_lite", LightGCNLite(k_layers=2, beta=0.3).fit(Rtr, W)),
    ]
    out = {"seed": SEED, "results": {}}
    for name, m in models:
        S = m.score(Rtr)
        p10 = RC.precision_at_k(Rtr, Rte, S, 10)
        r10 = RC.recall_at_k(Rtr, Rte, S, 10)
        out["results"][name] = {"p@10": round(p10, 4), "r@10": round(r10, 4)}

    with open("results/exp7_gnn_recommend.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()