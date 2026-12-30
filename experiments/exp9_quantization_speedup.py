"""选做6: 模型量化与推理加速 (MF嵌入对称INT8量化 + 评分/排序耗时对比)."""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ml"))
import data as D
import recommend as RC

os.makedirs("results", exist_ok=True)
SEED = 42


def quantize_symmetric(x):
    max_abs = float(np.max(np.abs(x))) + 1e-9
    scale = max_abs / 127.0
    q = np.clip(np.round(x / scale), -127, 127).astype(np.int8)
    return q, scale


def dequantize_symmetric(q, scale):
    return q.astype(np.float32) * scale


def leave_out(R, ratio=0.2, seed=42):
    rng = np.random.default_rng(seed)
    Rtr, Rte = np.zeros_like(R), np.zeros_like(R)
    for i in range(R.shape[0]):
        idx = np.where(R[i] > 0)[0]
        if len(idx) < 2:
            Rtr[i, idx] = R[i, idx]
            continue
        rng.shuffle(idx)
        cut = max(1, int(len(idx) * ratio))
        Rte[i, idx[:cut]] = 1.0
        Rtr[i, idx[cut:]] = 1.0
    return Rtr, Rte


def bench_score(P, Q, repeats=100):
    t0 = time.perf_counter()
    for _ in range(repeats):
        S = P @ Q.T
    return round((time.perf_counter() - t0) * 1000 / repeats, 4), S


def bench_topk_sort(S, repeats=30):
    t0 = time.perf_counter()
    for _ in range(repeats):
        _ = np.argsort(S, axis=1)
    return round((time.perf_counter() - t0) * 1000 / repeats, 4)


def main():
    d = D.load_all("data")
    users, items = d["users"], d["items"]
    R = D.build_matrix(d["inter"], len(users), len(items))
    Rtr, Rte = leave_out(R, 0.2, SEED)

    mf = RC.MF(k=16, epochs=40, seed=SEED).fit(Rtr)
    P32, Q32 = mf.P_.astype(np.float32), mf.Q_.astype(np.float32)
    P16, Q16 = P32.astype(np.float16), Q32.astype(np.float16)
    Pq, p_scale = quantize_symmetric(P32)
    Qq, q_scale = quantize_symmetric(Q32)
    Pdq = dequantize_symmetric(Pq, p_scale)
    Qdq = dequantize_symmetric(Qq, q_scale)

    # 模型大小
    bytes_fp32 = P32.nbytes + Q32.nbytes
    bytes_fp16 = P16.nbytes + Q16.nbytes
    bytes_int8 = Pq.nbytes + Qq.nbytes

    # 精度对比
    lat_s32, S32 = bench_score(P32, Q32)
    lat_sdq, Sdq = bench_score(Pdq, Qdq)
    p10_32 = RC.precision_at_k(Rtr, Rte, S32, 10)
    r10_32 = RC.recall_at_k(Rtr, Rte, S32, 10)
    p10_dq = RC.precision_at_k(Rtr, Rte, Sdq, 10)
    r10_dq = RC.recall_at_k(Rtr, Rte, Sdq, 10)

    # 排序耗时: FP32 vs INT8 分数排序（推理检索阶段加速）
    Sq, s_scale = quantize_symmetric(S32)
    Sdq_rank = dequantize_symmetric(Sq, s_scale)
    p10_rank = RC.precision_at_k(Rtr, Rte, Sdq_rank, 10)
    lat_sort_fp32 = bench_topk_sort(S32)
    lat_sort_int8 = bench_topk_sort(Sq)

    # 模拟线性层 FP32 vs FP16 vs INT8量化反量化推理
    rng = np.random.default_rng(SEED)
    X = rng.normal(0, 1, (64, 256)).astype(np.float32)
    W = rng.normal(0, 0.1, (256, 256)).astype(np.float32)
    Wq, w_scale = quantize_symmetric(W)
    Wdq = dequantize_symmetric(Wq, w_scale)
    W16 = W.astype(np.float16)

    def bench_mm(A, B, reps=40):
        t0 = time.perf_counter()
        for _ in range(reps):
            _ = A @ B
        return round((time.perf_counter() - t0) * 1000 / reps, 4)

    out = {
        "seed": SEED,
        "model_size": {
            "fp32_bytes": int(bytes_fp32),
            "fp16_bytes": int(bytes_fp16),
            "int8_bytes": int(bytes_int8),
            "int8_compression_ratio": round(bytes_fp32 / bytes_int8, 2),
        },
        "accuracy": {
            "mf_fp32_p@10": round(p10_32, 4),
            "mf_fp32_r@10": round(r10_32, 4),
            "mf_int8_dequant_p@10": round(p10_dq, 4),
            "mf_int8_dequant_r@10": round(r10_dq, 4),
            "mf_int8_rank_p@10": round(p10_rank, 4),
        },
        "latency_ms": {
            "score_fp32_ms": lat_s32,
            "score_int8_dequant_ms": lat_sdq,
            "topk_sort_fp32_ms": lat_sort_fp32,
            "topk_sort_int8_ms": lat_sort_int8,
            "linear_fp32_ms": bench_mm(X, W),
            "linear_int8_dequant_ms": bench_mm(X, Wdq),
            "linear_fp16_ms": bench_mm(X.astype(np.float16), W16),
        },
    }
    with open("results/exp9_quantization_speedup.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()