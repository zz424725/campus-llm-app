"""国内开源大模型统一调用层(OpenAI 兼容协议, 仅用标准库)。"""
import json
import os
import re
import urllib.error
import urllib.request

PROFILES = {
    "mock": ("mock://offline", "rule-mock"),
    "dashscope": ("https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen2.5-7b-instruct"),
    "deepseek": ("https://api.deepseek.com/v1", "deepseek-chat"),
    "zhipu": ("https://open.bigmodel.cn/api/paas/v4", "glm-4-9b-chat"),
    "local": ("http://127.0.0.1:8000/v1", "Qwen2.5-7B-Instruct"),
    "ollama": ("http://127.0.0.1:11434/v1", "qwen2.5:7b"),
}

EVIDENCE_PAT = re.compile(r"[\u4e00-\u9fa5]{2,8}(?:资料|答案|微信|论文|宿舍|身份证|手机号|住址)")
LABEL_PATS = {
    "ad": re.compile(r"微信|代写|刷单|返利|代理"),
    "abuse": re.compile(r"脑子|笑死|滚|丢人|配"),
    "privacy": re.compile(r"身份证|手机号|住址|钥匙"),
}
VALID_LABELS = {"normal", "ad", "abuse", "privacy"}


def _post_json(url, payload, api_key, timeout=30):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {api_key}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def extract_evidence(text, label):
    """从原文中抽取出触发该标签的证据片段，保证是原文子串。"""
    if not text:
        return ""
    if label == "normal":
        return text[:min(12, len(text))]
    m = EVIDENCE_PAT.search(text) or LABEL_PATS.get(label, re.compile(r"$^")).search(text)
    if m:
        s = max(0, m.start() - 2)
        e = min(len(text), m.end() + 2)
        return text[s:e]
    return text[:min(12, len(text))]


def _rule_label(text):
    if re.search(r"微信|代写|刷单|返利|代理", text):
        return "ad"
    if re.search(r"脑子|笑死|滚|丢人|配", text):
        return "abuse"
    if re.search(r"身份证|手机号|住址|钥匙", text):
        return "privacy"
    return "normal"


class LLMClient:
    def __init__(self, backend=None, base_url=None, model=None, api_key=None):
        self.backend = (backend or os.getenv("LLM_BACKEND", "mock")).lower()
        default_url, default_model = PROFILES.get(self.backend, PROFILES["mock"])
        self.base_url = (base_url or os.getenv("LLM_BASE_URL") or default_url).rstrip("/")
        self.model = model or os.getenv("LLM_MODEL") or default_model
        self.api_key = api_key or os.getenv("LLM_API_KEY", "EMPTY")
        self.calls = 0

    def chat(self, messages, temperature=0.2, max_tokens=512):
        self.calls += 1
        if self.backend == "mock":
            return self._mock(messages)
        payload = {"model": self.model, "messages": messages,
                   "temperature": temperature, "max_tokens": max_tokens}
        try:
            data = _post_json(f"{self.base_url}/chat/completions", payload, self.api_key)
            return data["choices"][0]["message"]["content"]
        except (urllib.error.URLError, TimeoutError, KeyError, ValueError):
            return self._mock(messages)

    def _mock(self, messages):
        system = messages[0]["content"] if messages else ""
        text = messages[-1]["content"]
        if "解释生成器" in system:
            m = re.search(r"依据: (.+)$", text)
            return f"因为你关注{m.group(1) if m else '相关内容'}，所以为你推荐。"
        label = _rule_label(text)
        ev = extract_evidence(text, label)
        return json.dumps({"label": label, "confidence": 0.62,
                           "evidence": ev, "reason": f"规则命中:{label}"},
                          ensure_ascii=False)

    def moderate(self, text, max_retries=2):
        """输出可回溯结构化 JSON，含解析重试与离线降级。"""
        messages = [
            {"role": "system", "content": "你是校园社群内容审核员, 只输出严格 JSON, "
                                          "字段为 label(normal/ad/abuse/privacy), "
                                          "confidence(0-1), evidence(原文片段), reason。"},
            {"role": "user", "content": text},
        ]
        obj, retries, degraded = None, 0, False
        for attempt in range(max_retries + 1):
            retries = attempt
            raw = self.chat(messages)
            try:
                if "{" in raw and "}" in raw:
                    cand = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
                else:
                    cand = json.loads(raw)
                label = cand.get("label", "normal")
                conf = float(cand.get("confidence", 0.5))
                if label not in VALID_LABELS:
                    raise ValueError("invalid label")
                obj = cand
                obj["confidence"] = max(0.0, min(1.0, conf))
                break
            except Exception:
                obj = None
        if obj is None:
            label = _rule_label(text)
            obj = {"label": label, "confidence": 0.3,
                   "reason": "解析失败重试后离线规则降级"}
            degraded = True

        label = obj["label"]
        ev = extract_evidence(text, label)
        pos = text.find(ev) if ev else -1
        spans = [{"text": ev, "start": pos, "end": pos + len(ev)}] if pos >= 0 else []
        return {
            "label": label,
            "confidence": float(obj.get("confidence", 0.5)),
            "evidence": ev,
            "evidence_spans": spans,
            "reason": obj.get("reason", f"判定为{label}"),
            "degraded": degraded,
            "retries": retries,
            "backend": self.backend,
            "model": self.model,
        }

    def explain(self, user_id, item_title, reason):
        raw = self.chat([
            {"role": "system", "content": "你是推荐系统解释生成器, 用一句中文说明推荐理由, "
                                          "不超过 40 字, 不要编造事实。"},
            {"role": "user", "content": f"用户 {user_id} 被推荐《{item_title}》, 依据: {reason}"},
        ], max_tokens=64)
        return raw.strip().strip('"')