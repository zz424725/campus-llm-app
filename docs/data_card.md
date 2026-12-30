# 数据说明书（Data Card）

## 1. 来源与生成方式
- 全部数据由 `scripts/gen_data.py` 合成，未使用公开数据集冒充自建数据。
- 生成命令：`python scripts/gen_data.py`
- 输出规模：`users=320 items=60 social=971 interactions=5290 texts=900`

## 2. 数据集明细
| 数据集 | 文件 | 规模 | 说明 |
|---|---|---|---|
| D1 交互 | `data/interactions.csv` | 5290 条，320 用户×60 内容 | 含 5% 误点噪声，`is_noise` 标记 |
| D2 文本 | `data/texts.csv` | 900 条 | 标签 normal/ad/abuse/privacy，含 8% 第二标注组噪声 |
| D3 社交 | `data/social.csv` | 971 条边 | 带权无向关系，用于 SocialMF |
| D4 情境 | `data/context.csv` | 与 D1 对齐 | 时段、设备、是否晚间 |

## 3. 关键字段与处理规则
- 用户/内容 ID：`u0001` 格式、`i0001` 格式。
- 交互矩阵：`ml/data.py build_matrix` 构造 0/1 矩阵。
- 文本特征：`build_text_matrix` 采用字符词袋 + 二元特征（已修正为 `X[i,vocab[c]]=1.0`）。
- 噪声：D1 的 5% 误点、D2 的 8% 标注噪声保留并对齐基线，报告中说明影响。