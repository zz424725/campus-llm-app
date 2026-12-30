# 选做实验记录：推荐多样性与新颖性指标

## 1. 动机
仅用 P@10 / R@10 评价推荐会偏向热门和同质化结果，补充覆盖率、类目多样性、新颖性指标，评估准确性与多样性的权衡。

## 2. 实验设计
- 脚本：`experiments/exp5_diversity_novelty.py`
- 随机种子：`SEED = 42`
- 输出：`results/exp5_diversity_novelty.json`
- 命令：`python experiments/exp5_diversity_novelty.py`
- 指标：
  - Coverage：推荐结果覆盖的物品数 / 物品总数
  - Category Diversity：Top-10 中不同类目数 / 10 的均值
  - Novelty：`-log2(物品流行度概率)` 的均值，越冷门越高

## 3. 结果
| 算法 | P@10 | R@10 | Coverage | Category Diversity | Novelty |
|---|---|---|---|---|---|
| Popularity | 0.1278 | 0.4216 | 0.8667 | 0.2856 | 5.6292 |
| ItemKNN | 0.2153 | 0.7103 | 1.0000 | 0.2659 | 5.8467 |
| MF | 0.1781 | 0.5876 | 1.0000 | 0.3528 | 5.9218 |

## 4. 结论
- ItemKNN 在准确率（P@10/R@10）和覆盖率上最优，但类目多样性略低（0.2659）。
- MF 多样性与新颖性最高（0.3528 / 5.9218），但准确率低于 ItemKNN。
- 实际系统可采用 ItemKNN 保准确率，并用类目打散/重排策略提升多样性，兼顾指标与体验。