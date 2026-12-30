"""选做2: 推荐多样性与新颖性指标评估 (ItemKNN vs MF vs Popularity)."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ml"))
import data as D
import recommend as RC

os.makedirs("results", exist_ok=True)
SEED = 42


def eval_metrics(Rtr, Rte, S, items, k=10):
    n_users = Rtr.shape[0]
    hit_items = []
    cat_sets = []
    unique_items = set()
    nov_scores = []
    # 物品流行度（训练集交互数）
    pop = (Rtr > 0).sum(axis=0).astype(float)
    pop_prob = pop / (pop.sum() + 1e-9)
    item_cats = [it["category"] for it in items]

    for i in range(n_users):
        cand = [j for j in np.argsort(S[i])[::-1] if Rtr[i, j] == 0][:k]
        if not cand:
            continue
        hit_items.extend(cand)
        cats = {item_cats[j] for j in cand}
        cat_sets.append(len(cats) / len(cand))
        unique_items.update(cand)
        for j in cand:
            # 新颖性: -log2(流行度概率)，越冷门越新颖
            nov_scores.append(float(-np.log2(pop_prob[j] + 1e-9)))

    coverage = len(unique_items) / len(items)
    category_diversity = float(np.mean(cat_sets)) if cat_sets else 0.0
    novelty = float(np.mean(nov_scores)) if nov_scores else 0.0
    return {
        "coverage": round(coverage, 4),
        "category_diversity": round(category_diversity, 4),
        "novelty": round(novelty, 4),
    }


def main():
    d = D.load_all("data")
    users, items = d["users"], d["items"]
    R = D.build_matrix(d["inter"], len(users), len(items))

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
        ("mf", RC.MF(k=16, epochs=40, seed=SEED).fit(Rtr)),
    ]

    out = {"seed": SEED, "k": 10, "results": {}}
    for name, model in models:
        S = model.score(Rtr)
        p10 = RC.precision_at_k(Rtr, Rte, S, 10)
        r10 = RC.recall_at_k(Rtr, Rte, S, 10)
        div = eval_metrics(Rtr, Rte, S, items, 10)
        out["results"][name] = {
            "p@10": round(p10, 4),
            "r@10": round(r10, 4),
            **div,
        }

    with open("results/exp5_diversity_novelty.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()