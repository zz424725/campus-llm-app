"""校园社群大模型推荐与审核平台后端（性能优化版）。

启动: python app/main.py  ->  http://127.0.0.1:8000
页面: 登录 / 发布 / 推荐流 / 审核反馈
"""
import os
import sys
import time

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ml"))
sys.path.insert(0, os.path.dirname(__file__))

import data as D  # noqa: E402
import llm_client  # noqa: E402
import recommend as RC  # noqa: E402

BASE = os.path.join(os.path.dirname(__file__), "..")
DATA = D.load_all(os.path.join(BASE, "data"))
N_U, N_I = len(DATA["users"]), len(DATA["items"])
R = D.build_matrix(DATA["inter"], N_U, N_I)
W = np.zeros((N_U, N_U), dtype=np.float32)
for a, b, w in D.social_edges(DATA["social"], N_U):
    W[a, b] = W[b, a] = w

USER_SET = {u["user_id"] for u in DATA["users"]}
ITEM_BY_ID = {it["item_id"]: it for it in DATA["items"]}

app = FastAPI(title="Campus Rec & Moderation")
app.mount("/static", StaticFiles(directory=os.path.join(BASE, "app", "static")), name="static")
ENGINE = {
    "rec": None,
    "llm": llm_client.LLMClient(),
    "cache": {},
    "audit": [],
    "S": None,
    "explain_cache": {},
    "warm_sec": 0.0,
}


@app.on_event("startup")
def _warm():
    t0 = time.time()
    rec = RC.ItemKNN(topk=30).fit(R)
    ENGINE["rec"] = rec
    # 批处理/预计算: 全局评分矩阵只算一次，避免每次请求重复 score(R)
    ENGINE["S"] = rec.score(R)
    ENGINE["warm_sec"] = round(time.time() - t0, 2)


@app.get("/", response_class=HTMLResponse)
def index():
    with open(os.path.join(BASE, "app", "static", "index.html"), encoding="utf-8") as f:
        return f.read()


@app.post("/api/login")
def login(body: dict):
    uid = body.get("user_id", "")
    if uid not in USER_SET:
        raise HTTPException(404, "user not found")
    return {"user_id": uid, "name": f"用户{uid[1:]}"}


@app.post("/api/publish")
def publish(body: dict):
    """发布内容: 先过审核, 通过后才进入推荐池。"""
    text = (body.get("text") or "").strip()
    if len(text) < 4:
        raise HTTPException(400, "text too short")
    res = ENGINE["llm"].moderate(text)
    ENGINE["audit"].append({"text": text, **res})
    return {"audit": res, "published": res["label"] == "normal"}


def _recommend_one(user_id: str, k: int):
    """单用户推荐内部实现，供单条和批处理接口复用。"""
    ck = f"{user_id}:{k}"
    if ck in ENGINE["cache"]:
        return ENGINE["cache"][ck]
    i = int(user_id[1:]) - 1
    S = ENGINE["S"]
    # 注释与实现对齐: 过滤已交互内容, 只保留未读候选 (R==0)
    cand = [j for j in np.argsort(S[i])[::-1] if R[i, j] == 0][:k]
    if not cand:
        cand = [j for j in np.argsort(S[i])[::-1]][:k]
    out = []
    # 预取该用户已交互过的内容，用于生成可核验的推荐依据
    hist_idx = np.where(R[i] > 0)[0]
    for j in cand:
        item_id = f"i{j + 1:04d}"
        it = ITEM_BY_ID[item_id]
        # 优先找同类别已交互内容，找不到就用历史第一条
        same_cat = [h for h in hist_idx if ITEM_BY_ID[f"i{h + 1:04d}"]["category"] == it["category"]]
        if same_cat:
            h = same_cat[0]
            hist_title = ITEM_BY_ID[f"i{h + 1:04d}"]["title"]
            reason = f"你曾交互《{hist_title}》，所以推荐同类《{it['category']}》内容"
        elif len(hist_idx) > 0:
            h = hist_idx[0]
            hist_title = ITEM_BY_ID[f"i{h + 1:04d}"]["title"]
            reason = f"你曾交互《{hist_title}》，推荐相关《{it['category']}》内容"
        else:
            reason = f"冷启动推荐当前热门《{it['category']}》内容"
        ek = f"{user_id}:{item_id}"
        if ek not in ENGINE["explain_cache"]:
            ENGINE["explain_cache"][ek] = ENGINE["llm"].explain(
                user_id, it["title"], reason
            )
        out.append({
            "item_id": it["item_id"],
            "title": it["title"],
            "category": it["category"],
            "score": round(float(S[i, j]), 4),
            "reason": ENGINE["explain_cache"][ek],
        })
    ENGINE["cache"][ck] = out
    return out


@app.get("/api/recommend")
def recommend(user_id: str, k: int = 10):
    """给指定用户返回 Top-K 推荐, 并附可核验的理由。"""
    if user_id not in USER_SET:
        raise HTTPException(404, "user not found")
    out = _recommend_one(user_id, k)
    return JSONResponse(out)


@app.post("/api/recommend/batch")
def recommend_batch(body: dict):
    """批处理推荐接口: 一次请求为多个用户返回 Top-K。"""
    user_ids = body.get("user_ids") or []
    k = int(body.get("k", 10))
    for uid in user_ids:
        if uid not in USER_SET:
            raise HTTPException(404, f"user not found: {uid}")
    return {"results": {uid: _recommend_one(uid, k) for uid in user_ids}}


@app.get("/api/audit")
def audit(limit: int = 20):
    return ENGINE["audit"][-limit:]


@app.get("/api/stats")
def stats():
    return {
        "users": N_U,
        "items": N_I,
        "interactions": len(DATA["inter"]),
        "llm_backend": ENGINE["llm"].backend,
        "llm_model": ENGINE["llm"].model,
        "warm_sec": ENGINE.get("warm_sec"),
        "cache_size": len(ENGINE["cache"]),
        "explain_cache_size": len(ENGINE["explain_cache"]),
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)