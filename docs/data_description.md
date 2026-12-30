# 数据说明书

## 1. 数据来源
全部数据由 `scripts/gen_data.py` 合成，未替换为公开数据集。
生成命令：`python scripts/gen_data.py`
生成结果：`users=320 items=60 social=971 interactions=5290 texts=900`

## 2. 数据集说明
| 编号 | 内容 | 文件 | 规模 | 关键字段 | 已知噪声 |
|---|---|---|---|---|---|
| D1 | 用户-内容交互 | data/interactions.csv | 5290 条，320 用户 × 60 内容 | user_id, item_id, is_noise | 5% 误点噪声 |
| D2 | 文本语料 | data/texts.csv | 900 条 | text, label | 8% 第二标注组噪声 |
| D3 | 社交关系 | data/social.csv | 971 条边 | src, dst, weight | 带权无向 |
| D4 | 情境特征 | data/context.csv | 与 D1 对齐 | 时段、设备、是否晚间 | 无 |

## 3. 字段与处理规则
- 用户/内容编号：`u0001`、`i0001` 格式。
- 交互矩阵：由 `ml/data.py build_matrix` 构造 0/1 隐式反馈矩阵。
- 文本特征：`build_text_matrix` 使用字符词袋 + 二元特征。
- D1 的 `is_noise` 5% 误点和 D2 的 8% 标注噪声保留并对齐基线，报告中说明其影响。