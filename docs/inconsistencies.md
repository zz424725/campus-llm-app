# 注释与实现不一致清单（最终版）

| 编号 | 文件/位置 | 注释说法 | 实际行为 | 影响 | 修正依据与修正后指标 | 复现方式 |
|---|---|---|---|---|---|---|
| 1 | ml/train.py run_cluster | 直接对交互矩阵聚类选k | 先对 R 做了行 L2 归一化再聚类 | K-Means k=2 轮廓系数从 ~0.27 掉到 0.1432 | 去掉行归一化后 k=2 轮廓系数恢复至 0.2619，多seed最优 0.2633 | `python ml/train.py --cluster`；`python experiments/exp1_grid_search.py` |
| 2 | ml/supervised.py LogisticRegression.fit | 损失=交叉熵+0.5*l2*‖w‖²，全批量梯度下降 | 权重梯度 X.T@err 未除以 n，偏置 err.mean 除以 n，l2 项也未与 1/n 对齐 | 权重与偏置更新尺度不一致，L2 实际作用被缩小约 n 倍 | 权重梯度除以 n 后，逻辑回归 Macro-F1 从 0.8311 恢复到 0.8999 | `python ml/train.py --supervised` |
| 3 | ml/data.py build_text_matrix | 词袋 + 二元特征，返回 X,y,vocab | 只累加词频未转二元；实际返回 X,y,vocab,labels 四个值 | 与注释不符，特征语义为词频计数 | 改为二元特征 `X[i, vocab[c]] = 1.0`，KNN/监督结果与注释语义一致 | `python ml/train.py --supervised` |
| 4 | ml/data.py build_matrix | 返回0/1隐式反馈矩阵 | 未过滤 is_noise 标记的误点噪声，全部置1 | 噪声交互进入训练/聚类 | 记录为已知数据特性，聚类/推荐保持全量以对齐基线 | `python scripts/gen_data.py` |
| 5 | ml/recommend.py SocialMF.fit | 目标 +alpha*sum W_ij*‖P_i-P_j‖²（拉近邻居） | 社交正则梯度用了 +=（梯度上升），实际把社交邻居推远 | SocialMF P@10 0.1422，冷启动 P@10 仅 0.01 | 改为梯度下降（-=）后 SocialMF P@10=0.195，冷启动=0.03；加社交初始化后 P@10=0.2025，冷启动=0.045 | `python ml/train.py --recommend`；`python experiments/exp2_socialmf_coldstart.py` |
| 6 | ml/llm_client.py extract_evidence | 返回原文中命中触发词的片段，可回溯 | 直接 return text[:12]，未用 EVIDENCE_PAT；normal 返回空串 | 证据不可靠，回溯统计仅96/200 | 按关键词正则定位并切片，回溯率提升至 200/200（Accuracy 0.825, Macro-F1 0.8091 不变） | `python ml/train.py --llm` |
| 7 | ml/llm_client.py moderate | 补齐解析失败重试与离线降级 | 解析失败直接返回 normal/0.0/""，无重试 | 鲁棒性不足 | 增加最多 2 次解析重试与离线规则降级；结构化输出含 evidence_spans/reason/degraded/retries | `python experiments/exp3_llm_structured_test.py` |
| 8 | app/main.py recommend | 过滤掉已交互内容，只保留未读候选 | 原代码写成 R[i,j] > 0，把已交互选出来了；且每次重算 score(R) | 推荐语义相反 + 性能差 | 改为 R[i,j] == 0，并加空候选兜底；预计算评分矩阵+缓存+批处理，P95 从 0.915ms 降到 0.06ms | `python experiments/exp4_p95_benchmark.py` |