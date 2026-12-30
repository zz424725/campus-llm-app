"""选做3: A/B 测试设计与线上指标模拟 (ItemKNN vs 多样性重排)."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ml"))
import data as D
import recommend as RC

os.makedirs("results", exist_ok=True)
SEED = 42


def diversify_rerank(S, Rtr, item_cats, k=10, penalty=0.3):
    """按类目打散重排: 同类目已出现则扣分."""
    n = S.shape[0]
    out = np.zeros_like(S)
    for i in range(n):
        cand = [j for j in np.argsort(S[i])[::-1] if Rtr[i, j] == 0]
        chosen, used_cat = [], {}
        pool = cand[:min(len(cand), k * 4)]
        while len(chosen) < k and pool:
            best_j, best_score = None, -1e9
            for j in pool:
                c = item_cats[j]
                sc = S[i, j] - penalty * used_cat.get(c, 0)
                if sc > best_score:
                    best_score, best_j = sc, j
            chosen.append(best_j)
            pool.remove(best_j)
            c = item_cats[best_j]
            used_cat[c] = used_cat.get(c, 0) + 1
        for j in chosen:
            out[i, j] = 1.0
    return out


def ab_metrics(Rtr, Rte, S, item_cats, k=10):
    n = Rtr.shape[0]
    clicks = []
    p_at_k = []
    divs = []
    for i in range(n):
        cand = [j for j in np.argsort(S[i])[::-1] if Rtr[i, j] == 0][:k]
        hit = sum(Rte[i, j] for j in cand)
        clicks.append(hit)
        p_at_k.append(hit / k)
        divs.append(len({item_cats[j] for j in cand}) / k)
    return {
        "users": n,
        "avg_clicks@10": round(float(np.mean(clicks)), 4),
        "ctr@10": round(float(np.mean(p_at_k)), 4),
        "category_diversity": round(float(np.mean(divs)), 4),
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

    # 模拟用户分流: 50% 对照组 A, 50% 实验组 B
    n_u = R.shape[0]
    perm = rng.permutation(n_u)
    group_a = perm[: n_u // 2]
    group_b = perm[n_u // 2:]

    model = RC.ItemKNN(topk=30).fit(Rtr)
    S_base = model.score(Rtr)
    item_cats = [it["category"] for it in items]
    S_div = diversify_rerank(S_base, Rtr, item_cats, k=10, penalty=0.3)

    res_a = ab_metrics(Rtr[group_a], Rte[group_a], S_base[group_a], item_cats, 10)
    res_b = ab_metrics(Rtr[group_b], Rte[group_b], S_div[group_b], item_cats, 10)

    # 两组 CTR 差值的简单 95% 置信区间（正态近似）
    p1, n1 = res_a["ctr@10"], res_a["users"]
    p2, n2 = res_b["ctr@10"], res_b["users"]
    se = float(np.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2))
    diff = p2 - p1
    ci_low, ci_high = round(diff - 1.96 * se, 4), round(diff + 1.96 * se, 4)

    out = {
        "seed": SEED,
        "split": "50/50 random user split",
        "group_a_control_itemknn": res_a,
        "group_b_treatment_diversify_rerank": res_b,
        "ctr_diff_b_minus_a": round(diff, 4),
        "ci95": [ci_low, ci_high],
        "significant_95": bool(ci_low > 0 or ci_high < 0),
    }
    with open("results/exp6_ab_test.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()