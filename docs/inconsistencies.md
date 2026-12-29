# 注释与实现不一致清单

| 编号 | 文件/位置 | 注释说法 | 实际行为 | 影响 | 修正依据 |
|---|---|---|---|---|---|
| 1 | ml/train.py run_cluster | 直接对交互矩阵聚类选k | 先对 R 做了行 L2 归一化再聚类 | K-Means k=2 轮廓系数从 ~0.27 掉到 0.1432 | 去掉行归一化后 k=2 轮廓系数恢复至 0.2669（多seed最优），接近任务书 0.2712 |
| 2 | ml/supervised.py LogisticRegression.fit | 损失=交叉熵+0.5*l2*||w||^2，全批量梯度下降 | 权重梯度 X.T@err 未除以 n，偏置 err.mean 除以 n，l2 项也未与 1/n 对齐 | 权重与偏置更新尺度不一致，L2 实际作用被缩小约 n 倍 | 统一按平均梯度更新后验证 L2 曲线 |
| 3 | ml/data.py build_text_matrix | 词袋 + 二元特征，返回 X,y,vocab | 只累加词频未转二元；实际返回 X,y,vocab,labels 四个值 | 与注释不符，特征语义为词频计数 | 按实际返回和词频特征记录/修正注释或实现 |
| 4 | ml/data.py build_matrix | 返回0/1隐式反馈矩阵 | 未过滤 is_noise 标记的误点噪声，全部置1 | 噪声交互进入训练/聚类 | 按需过滤或降权 |
| 5 | ml/recommend.py SocialMF.fit | 目标 +alpha*sum W_ij*||P_i-P_j||^2（拉近邻居） | 社交正则梯度用了 +=（梯度上升），实际把社交邻居推远 | SocialMF 比 MF 更差，冷启动 P@10 仅 0.01 | 改为梯度下降方向（-=）并调 alpha |
| 6 | ml/llm_client.py extract_evidence | 返回原文中命中触发词的片段，可回溯 | 直接 return text[:12]，未用 EVIDENCE_PAT；normal 返回空串 | 证据不可靠，回溯统计仅96/200 | 用 EVIDENCE_PAT/文本切片定位真实片段；明确 normal 证据口径 |
| 7 | ml/llm_client.py moderate | 补齐解析失败重试与离线降级 | 解析失败直接返回 normal/0.0/""，无重试 | 鲁棒性不足 | 加 JSON 解析重试与降级链 |