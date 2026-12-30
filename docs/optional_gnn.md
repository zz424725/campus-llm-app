# 选做实验记录：图神经网络推荐模型（LightGCN 简化版）

## 1. 动机
用纯 NumPy 实现极简 LightGCN 图传播（二部图 + 社交图），对比传统 ItemKNN 与热度基线。

## 2. 实现要点
- 脚本：`experiments/exp7_gnn_recommend.py`
- 随机种子：`SEED = 42`
- 输出：`results/exp7_gnn_recommend.json`
- 命令：`python experiments/exp7_gnn_recommend.py`
- 模型：`LightGCNLite(k_layers=2, beta=0.3)`，先做二部图对称归一化 `D_u^-0.5 R D_i^-0.5`，再做用户-用户二跳传播 `(P P^T)`，并叠加社交图 `D^-0.5 W D^-0.5` 聚合。

## 3. 结果
| 算法 | P@10 | R@10 |
|---|---|---|
| Popularity | 0.1278 | 0.4216 |
| ItemKNN | 0.2153 | 0.7103 |
| LightGCN-Lite | 0.1925 | 0.6351 |

## 4. 结论
- 简化版图传播显著优于热度基线，且接近 ItemKNN，验证了图结构（交互二部图 + 社交图）对推荐的增益。
- 由于未做可学习嵌入与负采样训练，纯传播版略低于强 ItemKNN；完整可训练版可作为后续方向。