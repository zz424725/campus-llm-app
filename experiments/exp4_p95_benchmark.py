"""必做4: 推荐接口优化前后的 P95 耗时分解实验."""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ml"))
import data as D
import llm_client
import recommend as RC

os.makedirs("results", exist_ok=True)
SEED = 42
N_REQ = 120


def p95(xs):
    xs = sorted(xs)
    idx = int(len(xs) * 0.95)
    return round(xs[min(idx, len(xs) - 1)], 3)


def run_bench():
    d = D.load_all("data")
    n_u, n_i = len(d["users"]), len(d["items"])
    R = D.build_matrix(d["inter"], n_u, n_i)
    rec = RC.ItemKNN(topk=30).fit(R)
    llm = llm_client.LLMClient(backend="mock")

    users = [f"u{i + 1:04d}" for i in range(40)]
    items = {it["item_id"]: it for it in d["items"]}

    # 优化前: 每次请求重算 score(R), 重建 items 字典, 无缓存, 无解释缓存
    old_recalc, old_read, old_post = [], [], []
    for n in range(N_REQ):
        uid = users[n % len(users)]
        k = 10
        t0 = time.perf_counter()
        # 阶段1: 读取交互矩阵行
        i = int(uid[1:]) - 1
        row = R[i]
        t1 = time.perf_counter()
        # 阶段2: 全量重算评分矩阵
        S = rec.score(R)
        t2 = time.perf_counter()
        # 阶段3: 过滤 + 重建字典 + 实时调 LLM explain
        cand = [j for j in np.argsort(S[i])[::-1] if row[j] == 0][:k]
        it_map = {it["item_id"]: it for it in d["items"]}
        out = []
        for j in cand:
            it = it_map[f"i{j + 1:04d}"]
            reason = f"与你关注方向相近的《{it['category']}》内容"
            _ = llm.explain(uid, it["title"], reason)
            out.append(it["item_id"])
        t3 = time.perf_counter()
        old_read.append((t1 - t0) * 1000)
        old_recalc.append((t2 - t1) * 1000)
        old_post.append((t3 - t2) * 1000)

    # 优化后: 预计算 S, 缓存推荐结果 + 缓存解释
    t_start = time.perf_counter()
    S_cached = rec.score(R)
    warm_ms = (time.perf_counter() - t_start) * 1000
    cache = {}
    exp_cache = {}

    new_read, new_calc, new_cache, new_post = [], [], [], []
    for n in range(N_REQ):
        uid = users[n % len(users)]
        k = 10
        ck = f"{uid}:{k}"
        t0 = time.perf_counter()
        i = int(uid[1:]) - 1
        row = R[i]
        t1 = time.perf_counter()
        if ck in cache:
            res = cache[ck]
            t2 = time.perf_counter()
            t3 = t2
        else:
            i_arr = S_cached[i]
            t2 = time.perf_counter()
            cand = [j for j in np.argsort(i_arr)[::-1] if row[j] == 0][:k]
            res = []
            for j in cand:
                iid = f"i{j + 1:04d}"
                it = items[iid]
                reason = f"与你关注方向相近的《{it['category']}》内容"
                ek = f"{uid}:{iid}"
                if ek not in exp_cache:
                    exp_cache[ek] = llm.explain(uid, it["title"], reason)
                res.append(iid)
            cache[ck] = res
            t3 = time.perf_counter()
        t4 = time.perf_counter()
        new_read.append((t1 - t0) * 1000)
        if ck in cache and t2 == t3:
            new_cache.append((t2 - t1) * 1000)
            new_calc.append(0.0)
            new_post.append(0.0)
        else:
            new_cache.append(0.0)
            new_calc.append((t2 - t1) * 1000)
            new_post.append((t3 - t2) * 1000)

    def total_p95(a, b, c, d_=None):
        if d_ is None:
            return p95([x + y + z for x, y, z in zip(a, b, c)])
        return p95([w + x + y + z for w, x, y, z in zip(a, b, c, d_)])

    out = {
        "seed": SEED,
        "n_requests": N_REQ,
        "warm_precompute_score_ms": round(warm_ms, 3),
        "before": {
            "read_matrix_p95_ms": p95(old_read),
            "recommend_calc_p95_ms": p95(old_recalc),
            "postprocess_llm_p95_ms": p95(old_post),
            "total_p95_ms": total_p95(old_read, old_recalc, old_post),
        },
        "after": {
            "read_matrix_p95_ms": p95(new_read),
            "recommend_calc_p95_ms": p95(new_calc),
            "cache_lookup_p95_ms": p95(new_cache),
            "postprocess_llm_p95_ms": p95(new_post),
            "total_p95_ms": total_p95(new_read, new_calc, new_cache, new_post),
        },
    }
    with open("results/exp4_p95_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    run_bench()