---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2412.15109"
venue: "ICLR 2025"
code: https://github.com/InternRobotics/Seer
summary: "RCL Awesome WAM 清单收录（WAMs）；细节以原文 PDF / 项目页为准。"
related:
  - paper-rcl-wam-robot-learning-control-survey.md
  - ../overview/rcl-awesome-wam-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2412_15109_predictive-inverse-dynamics-models-are-s.md
  - ../../sources/papers/rcl_awesome_wam_catalog.md
  - ../../sources/repos/awesome-world-action-models-rcl.md
original: ../../sources/papers/rcl_awesome_wam_2412_15109_predictive-inverse-dynamics-models-are-s.md
authors:
  - "Yang Tian"
  - "Sizhe Yang"
  - "Jia Zeng"
  - "Ping Wang"
  - "Dahua Lin"
  - "Hao Dong"
  - "Jiangmiao Pang"
institutions: [shanghai-ai-lab, pku, cuhk]
---

# Predictive Inverse Dynamics Models are Scalable Learners for Robotic Manipula...

**Predictive Inverse Dynamics Models are Scalable Learners for Robotic Manipulation** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 454/564** 篇，分组 **WAMs**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2412.15109v1 作者元数据](https://arxiv.org/abs/2412.15109v1)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2412.15109v1) 中明确匹配的已注册机构：Shanghai AI Laboratory、Peking University、Chinese University of Hong Kong。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

RCL Awesome WAM 清单收录（WAMs）；细节以原文 PDF / 项目页为准。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- RCL Awesome WAM 清单收录（WAMs）；细节以原文 PDF / 项目页为准。
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    IN["输入：语言指令 l、历史 RGB 图像、机器人状态 s"] --> TOK["Tokenizer：CLIP 文本编码 + 线性层；ViT + perceiver resampler；状态 MLP"]
    TOK --> ENC["Multi-modal encoder（GPT-2 式 Transformer），每个时间步追加 [FRS] 与 [INV] readout token"]
    ENC --> FRS["[FRS]：关注语言、历史图像与状态（条件视觉预见）"]
    FRS -->|"[INV] 额外关注 [FRS]（单向注意力）"| INV["[INV]：关注输入 token 与 [FRS]"]
    FRS --> IMGD["Image decoder（ViT）+ mask token：预测未来图像 o(t+n)，损失 L_fore"]
    INV --> ACTD["Action decoder（MLP）：预测动作序列，损失 L_inv"]
    IMGD --> LOSS["联合训练：L = α·L_fore + L_inv"]
    ACTD --> LOSS
```

图依据：论文 §3.2 End-to-End PIDM、§3.3 Model Architecture、§3.4 Implementation Details / Fig.2。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 454/564 |
| 分组 | WAMs |
| 出处 | ICLR 2025 |
| 论文 | <https://iclr.cc/virtual/2025/poster/28455> |
| 代码/项目 | <https://github.com/InternRobotics/Seer> |
| 子类 / 象限 | 视觉规划与IDM · Q2 · One Model × IDM |

## 核心机制（归纳）

### 策展导读要点

RCL Awesome WAM 清单收录（WAMs）；细节以原文 PDF / 项目页为准。

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://iclr.cc/virtual/2025/poster/28455) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **WAMs** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Predictive Inverse Dynamics Models are Scalable Learners for Robotic Manipula...」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **WAMs**，以及 Contribution 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **仿真评测与真机控制入口（`InternRobotics/Seer @ ee228e1`）**：官方仓库将 CALVIN（`eval_calvin.py`）与 LIBERO（`eval_libero.py`）DDP 评估及真机控制入口（`deploy.py` 封装 `SeerController` 6D 姿态转换）分开组织；实际部署须核对相机外参标定与逆动力学前向预测窗口。

## 源码运行时序图

以下对齐 `InternRobotics/Seer @ ee228e1` 的仿真评估（`eval_calvin.py` / `eval_libero.py`）与真机控制（`deploy.py`）主调用链：

```mermaid
sequenceDiagram
    autonumber
    participant CLI as eval_calvin.py / eval_libero.py / deploy.py
    participant Agent as SeerAgent (models/seer_model.py)
    participant Eval as eval_one_epoch_*_ddp
    participant Env as CALVIN / LIBERO Env 或 SeerController

    alt 仿真评估路径 (DDP)
        CLI->>CLI: get_parser() 解析配置并 init_distributed_device
        CLI->>Agent: 初始化 SeerAgent 并包装 DDP
        CLI->>Eval: eval_one_epoch_calvin_ddp / eval_one_epoch_libero_ddp
        loop Rollout 评测步
            Eval->>Agent: 传入多视角观测与语言指令预测未来图像及逆动力学动作
            Agent-->>Eval: 输出连续动作序列
            Eval->>Env: 步进仿真环境并记录任务成功率
        end
    else 真机部署路径 (deploy.py)
        CLI->>Env: 初始化 SeerController
        loop 控制循环
            Env-->>CLI: 获取观测并调用 pose6d <-> 4x4 矩阵变换
            CLI->>Env: 发送机械臂目标位姿与夹爪控制命令
        end
    end
```

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Contribution 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World-Action Models（RCL）](paper-rcl-wam-robot-learning-control-survey.md)
- 技术地图：[RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/rcl_awesome_wam_2412_15109_predictive-inverse-dynamics-models-are-s.md`](../../sources/papers/rcl_awesome_wam_2412_15109_predictive-inverse-dynamics-models-are-s.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://iclr.cc/virtual/2025/poster/28455>
- [arXiv PDF](https://arxiv.org/pdf/2412.15109)：已通读方法部分（实验与附录以略读为准）：§1 引言、§3（3.1–3.4）、§4 开头

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://iclr.cc/virtual/2025/poster/28455)
