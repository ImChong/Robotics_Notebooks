---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2603.16195"
venue: "2026"
code: https://github.com/Haodong-Yan/S-VAM
summary: "RCL Awesome WAM 清单收录（WAMs）；细节以原文 PDF / 项目页为准。"
related:
  - paper-rcl-wam-robot-learning-control-survey.md
  - ../overview/rcl-awesome-wam-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2603_16195_s-vam-shortcut-video-action-model-by-sel.md
  - ../../sources/papers/rcl_awesome_wam_catalog.md
  - ../../sources/repos/awesome-world-action-models-rcl.md
original: ../../sources/papers/rcl_awesome_wam_2603_16195_s-vam-shortcut-video-action-model-by-sel.md
authors:
  - "Haodong Yan"
  - "Zhide Zhong"
  - "Jiaguan Zhu"
  - "Junjie He"
  - "Weilin Yuan"
  - "Wenxuan Song"
  - "Xin Gong"
  - "Yingjie Cai"
  - "Guanyi Zhao"
  - "Xu Yan"
  - "Bingbing Liu"
  - "Ying-Cong Chen"
  - "Haoang Li"
institutions: [hkust-gz, huawei]
---

# S-VAM

**S-VAM: Shortcut Video-Action Model by Self-Distilling Geometric and Semantic Foresight** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 471/564** 篇，分组 **WAMs**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2603.16195v2 作者元数据](https://arxiv.org/abs/2603.16195v2)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2603.16195v2) 中明确匹配的已注册机构：Hong Kong University of Science and Technology (Guangzhou)、Huawei。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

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
    A["参考帧 I + 任务描述 P"] --> B["视频扩散模型 SVD<br/>只做一次去噪前向"]
    B --> C["取上采样块多层特征，插值对齐并按通道拼接<br/>得到 one-step 特征 F"]
    A --> R["冻结 VFM 编码参考帧<br/>得到参考表征 Y_ref"]
    C --> G["Geometric Decoupler<br/>时空 Transformer，拼接 F 与 Y_ref"]
    C --> S["Semantic Decoupler<br/>时空 Transformer，拼接 F 与 Y_ref"]
    R --> G
    R --> S
    G --> UP["Uni-Perceiver<br/>拼接 几何/语义 foresight 与原始 F"]
    S --> UP
    C --> UP
    UP --> Q["可学习 queries：Cross-Attn、Self-Attn、FFN<br/>压缩为 token F_agg"]
    Q --> DP["Diffusion Policy（DiT）<br/>F_agg 与任务文本嵌入经 cross-attention 条件化"]
    DP --> ACT["预测动作序列"]
    B -. "训练期：同一扩散轨迹的多步生成视频" .-> T["冻结 VFM（几何 / 语义）提取教师表征 Y_i"]
    T -. "自蒸馏损失 L_i = ‖F_i^K − Y_i‖²" .-> G
    T -. "自蒸馏损失" .-> S
```

图依据：论文 §3 / Fig.2（架构）与 Fig.1(b)（自蒸馏）；§3.2 公式 (3)-(7)，§3.3 公式 (8)。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 471/564 |
| 分组 | WAMs |
| 出处 | 2026 |
| 论文 | <https://arxiv.org/abs/2603.16195> |
| 代码/项目 | <https://github.com/Haodong-Yan/S-VAM> |
| 子类 / 象限 | 视觉规划与IDM · 高效推理与实时控制 · 三维多视角建模 · Q4 · Dual-system × IDM |

## 核心机制（归纳）

### 策展导读要点

RCL Awesome WAM 清单收录（WAMs）；细节以原文 PDF / 项目页为准。

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2603.16195) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **WAMs** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「S-VAM」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **WAMs**，以及 Contribution 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **三阶段解耦训练与快捷推理（`Haodong-Yan/S-VAM @ 70e89a0`）**：仓内提供 `data_collector.py` 采样视频特征、独立解耦器（`hidden2dino/`、`hidden2dpa/`）蒸馏几何与语义预见、动作训练（`step2_train_action_calvin.py`）与 `policy_evaluation/calvin_evaluate_our.py`；运行前需按 README 安装 CALVIN 与 ModelScope `s-vam-weights`。

## 源码运行时序图

以下对齐 `Haodong-Yan/S-VAM @ 70e89a0` 的三阶段训练及 CALVIN 评测主链路：

```mermaid
sequenceDiagram
    autonumber
    participant Col as data_collector.py
    participant Dec as hidden2dino / hidden2dpa (train_new_st.py)
    participant Act as step2_train_action_calvin.py
    participant Eval as policy_evaluation/calvin_evaluate_our.py

    Col->>Col: 收集 CALVIN 轨迹并缓存中间潜变量特征
    Col->>Dec: 训练自蒸馏几何与语义解耦预见头 (shortcut foresight)
    Dec->>Act: 加载解耦预见器联合训练 CALVIN 动作策略
    Act->>Eval: 启动 --force_eval 验证快捷单前向闭环任务成功率
```

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Contribution 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World-Action Models（RCL）](paper-rcl-wam-robot-learning-control-survey.md)
- 技术地图：[RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/rcl_awesome_wam_2603_16195_s-vam-shortcut-video-action-model-by-sel.md`](../../sources/papers/rcl_awesome_wam_2603_16195_s-vam-shortcut-video-action-model-by-sel.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2603.16195>
- [arXiv PDF](https://arxiv.org/pdf/2603.16195)：已通读方法部分（实验与附录以略读为准）：§3 Method（3.1 Preliminaries、3.2 Foresight Distillation、3.3 Action Expert）、Fig.2

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2603.16195)
