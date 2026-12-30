# 接口约定

## 1. 页面与静态资源
- `GET /`：返回 `app/static/index.html`，包含登录、发布、推荐流、审核记录四个页面区域。

## 2. 登录与发布
- `POST /api/login`
  - 请求：`{"user_id": "u0001"}`
  - 返回：`{"user_id": "u0001", "name": "用户0001"}`
  - 异常：用户不存在返回 404。
- `POST /api/publish`
  - 请求：`{"text": "内容正文"}`
  - 校验：长度 < 4 返回 400。
  - 返回：`{"audit": {审核结构化JSON}, "published": bool}`

## 3. 推荐接口
- `GET /api/recommend?user_id=u0001&k=10`
  - 返回数组：`[{"item_id","title","category","score","reason"}]`
  - 逻辑：过滤已交互（`R[i,j]==0`），无候选时兜底返回评分最高 Top-K。
- `POST /api/recommend/batch`
  - 请求：`{"user_ids": ["u0001","u0002"], "k": 10}`
  - 返回：`{"results": {"u0001": [...], ...}}`

## 4. 审核与统计
- `GET /api/audit?limit=20`：返回最近审核记录数组，含 `text/label/confidence/evidence/evidence_spans/reason/retries/degraded/backend/model`。
- `GET /api/stats`：返回用户数、内容数、交互数、模型名、预计算耗时、缓存大小等。

## 5. 审核结构化 JSON 字段
| 字段 | 类型 | 说明 |
|---|---|---|
| label | string | normal/ad/abuse/privacy |
| confidence | float | 0-1 |
| evidence | string | 原文可回溯证据片段 |
| evidence_spans | array | `[{"text","start","end"}]` 字符偏移 |
| reason | string | 判定理由 |
| degraded | bool | 是否触发离线降级 |
| retries | int | JSON 解析重试次数 |
| backend / model | string | 后端与模型标识 |