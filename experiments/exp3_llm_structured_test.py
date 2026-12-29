"""必做3: 验证大模型审核模块的结构化JSON、解析失败重试与离线降级."""
import json
import os
import sys

sys.path.append("ml")
import data as D
import llm_client as LC

os.makedirs("results", exist_ok=True)


def main():
    d = D.load_all("data")
    cli = LC.LLMClient(backend="mock")

    # 1. 正常结构化输出与证据回溯
    samples = d["texts"][:10]
    normal_out = []
    ok_ev = 0
    for t in samples:
        res = cli.moderate(t["text"])
        in_text = bool(res["evidence"]) and (res["evidence"] in t["text"])
        if in_text:
            ok_ev += 1
        normal_out.append({
            "text": t["text"],
            "gold": t["label"],
            "label": res["label"],
            "confidence": res["confidence"],
            "evidence": res["evidence"],
            "evidence_spans": res["evidence_spans"],
            "degraded": res["degraded"],
            "retries": res["retries"],
            "evidence_in_text": in_text,
        })

    # 2. 模拟模型返回非法 JSON，测试重试与降级
    orig_chat = cli.chat
    state = {"n": 0}

    def bad_once(messages, **kw):
        state["n"] += 1
        if state["n"] == 1:
            return "not a json"
        return json.dumps({"label": "ad", "confidence": 0.8, "reason": "retry ok"})

    cli.chat = bad_once
    retry_res = cli.moderate("加我微信代写作业")
    cli.chat = orig_chat

    # 3. 持续非法 JSON，触发离线降级
    cli.chat = lambda messages, **kw: "broken"
    degrade_res = cli.moderate("加我微信代写作业")
    cli.chat = orig_chat

    out = {
        "normal_evidence_ok": f"{ok_ev}/{len(samples)}",
        "normal_samples": normal_out,
        "retry_case": {"retries": retry_res["retries"], "degraded": retry_res["degraded"],
                       "label": retry_res["label"], "evidence": retry_res["evidence"]},
        "degrade_case": {"retries": degrade_res["retries"], "degraded": degrade_res["degraded"],
                         "label": degrade_res["label"], "evidence": degrade_res["evidence"]},
    }
    with open("results/exp3_llm_structured_test.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()