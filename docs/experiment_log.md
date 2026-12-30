# 实验日志（最终版）

环境：Windows PowerShell 5.1 + Anaconda Python 3.14 (`E:\anaconda\python.exe`)
仓库：https://github.com/zz424725/campus-llm-app

## 1. 基线与数据生成
- 命令：`python scripts/gen_data.py`
- 输出：`users=320 items=60 social=971 interactions=5290 texts=900`
- 命令：`python ml/train.py --all`
- 输出目录：`reports/`

## 2. 代码审计与不一致修复
- 清单：`docs/inconsistencies.md`（8 条）
- 关键修复与结果：
  1. `ml/train.py` 去 K-Means 行归一化：轮廓系数 0.1432 → 0.2619
  2. `ml/supervised.py` LR 梯度除以 n：Macro-F1 0.8311 → 0.8999
  3. `ml/data.py` 词频改二元特征：对齐注释语义
  4. `ml/recommend.py` SocialMF 正则符号 `+=` 改 `-=`：P@10 0.1422 → 0.195，冷启动 0.01 → 0.03
  5. `ml/llm_client.py` 证据抽取改关键词定位 + 重试/降级：回溯 96/200 → 200/200
  6. `app/main.py` 候选过滤 `>0` 改 `==0` + 预计算缓存 + 批处理 + 兜底

## 3. 必做1：超参数验证实验
- 脚本：`experiments/exp1_grid_search.py`、`experiments/plot_exp1.py`
- 随机种子：`SEED = 42`（K-Means 多种子 42~46）
- 输出：`results/exp1_grid_search.json`、`results/exp1_curves.png`
- 命令：
  - `python experiments/exp1_grid_search.py`
  - `python experiments/plot_exp1.py`
- 结果：
  - 逻辑回归 L2：`0.0001~0.2` 平台期 Macro-F1=0.8999，`0.3` 起下降至 `0.0741`；最终选 `lr=0.2, l2=0.01`（与最高分并列且正则适中，不选极端弱/强正则）
  - K-Means：最优 `k=2`，单次 0.2619，多种子最优 `best_silhouette=0.2633`

## 4. 必做2：SocialMF 冷启动复现与改进
- 脚本：`experiments/exp2_socialmf_coldstart.py`
- 随机种子：`SEED = 42`
- 输出：`results/exp2_socialmf_coldstart.json`
- 命令：`python experiments/exp2_socialmf_coldstart.py`
- 结果：
  - 冷启动用户：20 人，平均社交度 4.146，0 个孤立用户
  - 原 bug（梯度符号反）：P@10=0.1422，冷启动 P@10=0.01（复现任务书基线）
  - 修复符号：P@10=0.195，冷启动=0.03
  - 修复+社交邻居初始化：P@10=0.2025，冷启动=0.045

## 5. 必做3：大模型模块改造
- 代码：`ml/llm_client.py`
- 脚本：`experiments/exp3_llm_structured_test.py`
- 输出：`reports/llm.md`、`results/exp3_llm_structured_test.json`
- 命令：
  - `python ml/train.py --llm`
  - `python experiments/exp3_llm_structured_test.py`
- 结果：
  - 200 条审核：Accuracy=0.825，Macro-F1=0.8091，证据回溯 96/200 → 200/200
  - 结构化测试：正常证据 10/10；模拟非法 JSON 重试 `retries=1` 成功；持续非法降级 `degraded=true`

## 6. 必做4：性能优化与 P95 分解
- 代码：`app/main.py`（预计算评分矩阵、推荐缓存、解释缓存、`/api/recommend/batch`）
- 脚本：`experiments/exp4_p95_benchmark.py`
- 输出：`results/exp4_p95_benchmark.json`
- 命令：`python experiments/exp4_p95_benchmark.py`
- 结果（120 次请求 P95）：
  - 优化前总 P95：0.915 ms（读矩阵 0.002、推荐计算 0.822、后处理 0.143）
  - 优化后总 P95：0.06 ms（读矩阵 0.001、缓存/计算 0.0、后处理 0.059）
  - 启动预计算评分矩阵一次耗时：0.639 ms

## 7. 必做5：可解释性
- 代码：`app/main.py`、`app/static/index.html`
- 实现：
  - 推荐理由引用用户历史已交互同类内容，冷启动带兜底
  - 审核结果展示 `evidence` 在原文中的高亮位置、判定理由、重试与降级状态
- 验收：`python app/main.py` 后访问 http://127.0.0.1:8000，完成登录/发布/推荐流/审核记录四页面闭环