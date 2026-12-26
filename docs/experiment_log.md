# 实验日志

环境：Windows PowerShell 5.1 + Anaconda Python 3.14 (`E:\anaconda\python.exe`)

## 1. 基线数据生成与复现

- 命令：`python scripts/gen_data.py`
- 输出：`users=320 items=60 social=971 interactions=5290 texts=900`
- 命令：`python ml/train.py --all`
- 输出目录：`reports/`

### 基线观测值
- 有监督分类（reports/supervised.md）：NB Accuracy 0.9111 / Macro-F1 0.8999；KNN k=9 Macro-F1 0.8951；LR 不同 L2 有波动
- K-Means（reports/cluster.md）：k=2 silhouette=0.1432（与任务书 0.2712 存在差异，待排查）
- 推荐对比（reports/recommend.md）：itemknn P@10=0.2153，mf=0.1781，socialmf=0.1422；冷启动 socialmf=0.01
- 大模型审核（reports/llm.md）：Accuracy=0.825，Macro-F1=0.8091，证据回溯 96/200