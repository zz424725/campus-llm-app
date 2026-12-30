"""必做2: SocialMF 冷启动 P@10=0.01 复现、成因分析与改进对比."""
import json
import os
import sys
import numpy as np

sys.path.append("ml")
import data as D
import recommend as RC

SEED = 42
os.makedirs("results", exist_ok=True)


class SocialMFVariant(RC.SocialMF):
    """可控梯度符号与社交初始化的变体，用于复现与改进对比。"""

    def __init__(self, k=16, epochs=40, lr=0.01, lam=0.05, alpha=0.6,
                 seed=42, grad_sign=1, init_social=False):
        super().__init__(k=k, epochs=epochs, lr=lr, lam=lam, alpha=alpha, seed=seed)
        self.grad_sign = grad_sign
        self.init_social = init_social

    def fit(self, R, W):
        rng = np.random.default_rng(self.seed)
        n, m = R.shape
        self.P_ = rng.normal(0, 0.1, (n, self.k))
        self.Q_ = rng.normal(0, 0.1, (m, self.k))
        D_row = W.sum(axis=1)
        if self.init_social:
            for i in range(n):
                nbr = np.where(W[i] > 0)[0]
                if len(nbr) > 0:
                    self.P_[i] = (W[i, nbr, None] * self.P_[nbr]).sum(axis=0) / (D_row[i] + 1e-9)
        for _ in range(self.epochs):
            for i in range(n):
                idx = np.where(R[i] > 0)[0]
                for j in idx:
                    err = R[i, j] - self.P_[i] @ self.Q_[j]
                    self.P_[i] += self.lr * (err * self.Q_[j] - self.lam * self.P_[i])
                    self.Q_[j] += self.lr * (err * self.P_[i] - self.lam * self.Q_[j])
                if D_row[i] > 0:
                    diff = (W[i][:, None] * (self.P_[i] - self.P_)).sum(axis=0)
                    self.P_[i] += self.grad_sign * self.lr * self.alpha * diff
        return self


def eval_score(Rtr, Rte, S, name):
    p10 = RC.precision_at_k(Rtr, Rte, S, 10)
    r10 = RC.recall_at_k(Rtr, Rte, S, 10)
    cp, nc = RC.cold_start_users(Rtr, Rte, S, 10)
    return {"name": name, "p@10": round(p10, 4), "r@10": round(r10, 4),
            "cold_p@10": round(cp, 4), "cold_users": nc}


def main():
    d = D.load_all("data")
    users, items = d["users"], d["items"]
    R = D.build_matrix(d["inter"], len(users), len(items))
    # 与 train.py 相同的按用户留出 20%
    rng = np.random.default_rng(42)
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

    W = np.zeros((len(users), len(users)), dtype=np.float32)
    for a, b, w in D.social_edges(d["social"], len(users)):
        W[a, b] = W[b, a] = w

    # 冷启动用户统计：训练集交互 < 3 的用户
    cold_idx = np.where((Rtr > 0).sum(axis=1) < 3)[0]
    cold_deg = W[cold_idx].sum(axis=1)
    cold_stats = {
        "cold_users": int(len(cold_idx)),
        "cold_mean_social_degree": round(float(cold_deg.mean()), 3),
        "cold_zero_social_users": int((cold_deg == 0).sum()),
    }

    rows = []

    mf = RC.MF(k=16, epochs=40, seed=SEED).fit(Rtr)
    rows.append(eval_score(Rtr, Rte, mf.score(Rtr), "mf"))

    # 复现原 bug：社交正则梯度符号写反 (+=)，冷启动应回到 0.01
    sm_bug = SocialMFVariant(k=16, epochs=40, alpha=0.6, seed=SEED, grad_sign=1).fit(Rtr, W)
    rows.append(eval_score(Rtr, Rte, sm_bug.score(Rtr), "socialmf_bug_sign_plus"))

    # 修复符号
    sm_fix = SocialMFVariant(k=16, epochs=40, alpha=0.6, seed=SEED, grad_sign=-1).fit(Rtr, W)
    rows.append(eval_score(Rtr, Rte, sm_fix.score(Rtr), "socialmf_fixed_sign"))

    # 改进A：修复符号 + 社交邻居初始化
    sm_init = SocialMFVariant(k=16, epochs=40, alpha=0.6, seed=SEED,
                              grad_sign=-1, init_social=True).fit(Rtr, W)
    rows.append(eval_score(Rtr, Rte, sm_init.score(Rtr), "socialmf_fixed_plus_social_init"))

    # 改进B：冷启动用户用 ItemKNN 分数兜底，其余用 SocialMF
    iknn = RC.ItemKNN(topk=30).fit(Rtr)
    S_iknn = iknn.score(Rtr)
    S_sm = sm_fix.score(Rtr)
    S_hyb = S_sm.copy()
    S_hyb[cold_idx] = S_iknn[cold_idx]
    rows.append(eval_score(Rtr, Rte, S_hyb, "socialmf_fixed_cold_start_fallback_itemknn"))

    out = {"seed": SEED, "cold_stats": cold_stats, "results": rows}
    with open("results/exp2_socialmf_coldstart.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()