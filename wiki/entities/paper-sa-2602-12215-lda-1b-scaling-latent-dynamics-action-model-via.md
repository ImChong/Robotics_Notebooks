---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2027-01-02
arxiv: "2602.12215"
venue: "arXiv 2026"
code: https://github.com/jiangranlv/latent-dynamics-action
summary: "Scales latent dynamics action model via universal embodied data ingestion."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/sun_awesome_wm_2602_12215_lda-1b-scaling-latent-dynamics-action-mo.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
  - ../../sources/papers/sa-2602-12215-lda-1b-scaling-latent-dynamics-action-model-via_arxiv_2602_12215.md
  - ../../sources/repos/jiangranlv-latent-dynamics-action.md
  - ../../sources/sites/sa-2602-12215-lda-1b-scaling-latent-dynamics-action-model-via-project.md
original:
  - ../../sources/papers/sa-2602-12215-lda-1b-scaling-latent-dynamics-action-model-via_arxiv_2602_12215.md
authors:
  - "Jiangran Lyu"
  - "Kai Liu"
  - "Xuheng Zhang"
  - "Haoran Liao"
  - "Yusen Feng"
  - "Wenxuan Zhu"
  - "Tingrui Shen"
  - "Jiayi Chen"
  - "Jiazhao Zhang"
  - "Yifei Dong"
  - "Wenbo Cui"
  - "Senmao Qi"
  - "Shuo Wang"
  - "Yixin Zheng"
  - "Mi Yan"
  - "Xuesong Shi"
  - "Haoran Li"
  - "Dongbin Zhao"
  - "Ming-Yu Liu"
  - "Zhizheng Zhang"
  - "Li Yi"
  - "Yizhou Wang"
  - "He Wang"
institutions: [casia, baai, sysu, pku, nvidia, tsinghua]
---

# LDA-1B

**LDA-1B: Scaling Latent Dynamics Action Model via Universal Embodied Data Ingestion** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 199/571** 篇，分组 **62 Joint WAM & Unified VLA-World Models**。

> 署名核对（2027-01-02）：[arXiv:2602.12215v2 作者元数据](https://arxiv.org/abs/2602.12215v2)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2602.12215v2) 中明确匹配的已注册机构：CASIA、BAAI、Sun Yat-sen University、Peking University、NVIDIA、Tsinghua University。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

Scales latent dynamics action model via universal embodied data ingestion.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Scales latent dynamics action model via universal embodied data ingestion.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    D1["EI-30k 异构数据：机器人 / 人类，真实 / 仿真"] --> R{"按数据质量分角色"}
    R -->|"高质量示教"| T1["全部四个目标：策略、前向动力学、逆动力学、视觉预测"]
    R -->|"低质量轨迹"| T2["仅动力学与视觉预测"]
    R -->|"无动作标注的人类视频"| T3["仅视觉预测"]
    T1 --> M
    T2 --> M
    T3 --> M
    O["当前观测 + 语言指令"] --> V["预训练 VLM（冻结）编码为条件 tokens"]
    V --> M["MM-DiT：动作专家与视觉专家共享自注意力<br/>AdaLN 注入时间步与任务嵌入"]
    N["带噪动作 chunk + 带噪未来 DINO（冻结）视觉潜变量<br/>缺失模态用 register token 占位"] --> M
    M --> Out["去噪的动作序列 + 未来 DINO 特征<br/>flow-matching 损失按任务选择性激活"]
    Out --> Post["预训练后针对下游任务微调（仿真 / 真机）"]
```

图依据：论文 §III A–E / Fig.2、§IV

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 199/571 |
| 分组 | 62 Joint WAM & Unified VLA-World Models |
| 出处 | arXiv 2026 |
| 论文 | <https://arxiv.org/abs/2602.12215> |
| 代码/项目 | <https://github.com/jiangranlv/latent-dynamics-action> |

## 核心机制（归纳）

LDA-1B 的双分支共享注意力在不同频率上预测动作和视觉潜变量，按示教质量决定使用的监督目标。

## 评测与指标

冻结 DINOv3，视觉目标 3 Hz、动作 10 Hz。高质轨迹训练四个目标，低质轨迹用于动力学和视觉预测，无动作视频只监督视觉预测。RoboCasa-GR1 平均 55.4%，同源 GR00T-EI10k 为 51.3%。真机表 IV 的两个任务混入低质轨迹后各提升 10 个百分点。

## 与其他工作对比

同分组的项目索引见[技术地图](../overview/sun-awesome-wm-technology-map.md)。对照实验时保留各原文的任务、输入和评分口径。

## 结论

异构数据的收益来自视觉潜空间、角色分配和共享动力学的组合。

- 把缺失动作与低质量动作设为不同监督类别。
- 对照真机部分得分及超时条件后再比较成功率。
- 将腕部坐标、相机外参和视频动作采样频率纳入数据检查。

## 原文核对

通读第 I–VI 节、表 I–IV 与附录 A–E，含 24 项仿真明细、真机评分细则与 EI-30k 数据对齐。

[论文 PDF](https://arxiv.org/pdf/2602.12215v2) · [原文归档](../../sources/papers/sa-2602-12215-lda-1b-scaling-latent-dynamics-action-model-via_arxiv_2602_12215.md)

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant E as train_LDA.py
  participant D as DataLoader
  participant F as QwenUWM_MMDiT
  participant H as 动作与视觉扩散头
  participant A as Accelerator
  E->>D: 按配置建立单任务或多任务加载器
  D->>E: 产生图像、语言和动作样本
  E->>F: forward 读取目标动作及未来图像
  F->>H: 以 VLM 隐状态和当前观测作条件
  H->>F: 返回所配置训练损失
  F->>E: 交回损失
  E->>A: 反传更新并按步保存检查点
```

图覆盖公开训练框架与 QwenUWM_MMDiT 配置。数据加载区分单任务与混合任务，配置决定监督项。

> 核对依据（2026-12-09）：[`jiangranlv/latent-dynamics-action@06e6a274`](https://github.com/jiangranlv/latent-dynamics-action/tree/06e6a274a9086cc26635a9fe663866335eb30fc5) · [`README.md`](https://github.com/jiangranlv/latent-dynamics-action/blob/06e6a274a9086cc26635a9fe663866335eb30fc5/README.md)、[`lda/training/train_LDA.py`](https://github.com/jiangranlv/latent-dynamics-action/blob/06e6a274a9086cc26635a9fe663866335eb30fc5/lda/training/train_LDA.py)、[`lda/model/framework/QwenUWM_MMDiT.py`](https://github.com/jiangranlv/latent-dynamics-action/blob/06e6a274a9086cc26635a9fe663866335eb30fc5/lda/model/framework/QwenUWM_MMDiT.py)。

## 工程实践

按附录 D 校验腕部参考系、相机外参和 LeRobot 2.1 时间戳。真机表 VII–VIII 有连续评分和部分得分，跨模型对照需保留原试验及计分协议。

## 常见误区与局限

固定 DINO 特征、以头部第一视角为主的数据限制了对新视角和其他传感器的泛化。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [原文归档](../../sources/papers/sa-2602-12215-lda-1b-scaling-latent-dynamics-action-model-via_arxiv_2602_12215.md)
- [官方源码及版本](../../sources/repos/jiangranlv-latent-dynamics-action.md)
- [官方项目页核对](../../sources/sites/sa-2602-12215-lda-1b-scaling-latent-dynamics-action-model-via-project.md)
- [`sources/papers/sun_awesome_wm_2602_12215_lda-1b-scaling-latent-dynamics-action-mo.md`](../../sources/papers/sun_awesome_wm_2602_12215_lda-1b-scaling-latent-dynamics-action-mo.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2602.12215>
- [arXiv PDF](https://arxiv.org/pdf/2602.12215)：已通读方法部分（实验与附录以略读为准）：Abstract、§I、§III A–E（UWM 预备、多任务共训练、预测目标表示、MM-DiT、预训练与微调）、§IV 数据集概述

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2602.12215)
