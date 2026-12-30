# 系统模块设计与数据流

## 1. 总体分层

```mermaid
flowchart TD
    subgraph 数据层
        D[scripts/gen_data.py 合成数据 D1-D4]
    end
    subgraph 算法与模型层
        M1[ml/data.py 数据加载与特征构造]
        M2[ml/supervised.py 四类有监督分类]
        M3[ml/cluster.py K-Means 与轮廓系数]
        M4[ml/recommend.py ItemKNN/MF/SocialMF]
        M5[ml/llm_client.py 大模型审核与解释]
    end
    subgraph 实验与报告层
        E[experiments/exp1~exp4 实验脚本]
        R[results/ 与 reports/ 输出]
    end
    subgraph 服务与前端层
        A[app/main.py FastAPI 接口]
        F[app/static/index.html 四页面]
    end
    D --> M1
    M1 --> M2 & M3 & M4
    M2 & M3 & M4 & M5 --> E --> R
    M1 & M4 & M5 --> A --> F