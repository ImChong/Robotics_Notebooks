---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2027-01-02
arxiv: "2512.13030"
code: https://github.com/thu-ml/Motus
venue: "arXiv 2025"
summary: "Motus 用共享注意力连接视觉理解、视频生成与动作专家，通过光流潜动作和分阶段训练统一建模视频、动作与机器人控制。"
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
  - ./paper-motubrain.md
  - ./paper-motus2.md
sources:
  - ../../sources/repos/thu-ml-motus.md
  - ../../sources/papers/motus_arxiv_2512_13030.md
  - ../../sources/papers/sun_awesome_wm_2512_13030_motus-a-unified-latent-action-world-mode.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
original:
  - ../../sources/papers/motus_arxiv_2512_13030.md
authors:
  - "Hongzhe Bi"
  - "Hengkai Tan"
  - "Shenghao Xie"
  - "Zeyuan Wang"
  - "Shuhe Huang"
  - "Haitian Liu"
  - "Ruowen Zhao"
  - "Yao Feng"
  - "Chendong Xiang"
  - "Yinze Rong"
  - "Hongyan Zhao"
  - "Hanyu Liu"
  - "Zhizhong Su"
  - "Lei Ma"
  - "Hang Su"
  - "Jun Zhu"
institutions: [pku, tsinghua, horizon-robotics]
---

# Motus

**Motus: A Unified Latent Action World Model** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 203/571** 篇，分组 **62 Joint WAM & Unified VLA-World Models**。以下以 arXiv v2 为准，保留该策展清单的索引位置。

> 署名核对（2027-01-02）：[arXiv:2512.13030v2 原文首页](https://arxiv.org/html/2512.13030v2)（[作者元数据](https://arxiv.org/abs/2512.13030v2)）。署名机构：Peking University；Tsinghua University（含联合实验室署名）；Horizon Robotics。按论文署名保留机构名称；不把资助、机器人平台或独立研究者作机构。

## 一句话定义

Motus 用同一组理解、生成和动作专家建模视觉与动作，通过更换推理时固定的条件，支持策略、世界模型、逆动力学、视频生成与联合预测。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- 光流潜动作让无动作标注的视频也能用于动作专家预训练，目标机器人仍使用自己的动作轨迹微调。
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
  INP["输入: 当前观测 o_t + 语言指令 + 本体状态"] --> UND["理解专家: Qwen3-VL-2B (预训练 VLM)"]
  INP --> GEN["生成专家: Wan 2.2 5B (预训练视频生成模型)\n预测未来视频, 帧率为动作的约 1/6"]
  INP --> ACTX["动作专家: 与 Wan 同深度的 Transformer\nAdaLN 注入 rectified flow 时间步"]
  UND --> MOT["Tri-model Joint Attention\n(Mixture-of-Transformers, 共享多头自注意力)"]
  GEN --> MOT
  ACTX --> MOT
  MOT --> OUTV["未来视频"]
  MOT --> OUTA["动作块 a_t+1:t+k"]
  FLOW["光流 (DPFlow) → RGB 图"] --> VAE["DC-AE 编码为 4×512 token\n→ 轻量编码器压成 14 维潜动作"]
  VAE -. "无动作标注数据的潜动作监督" .-> ACTX
  ST1["阶段 1: 视频生成预训练"] --> ST2["阶段 2: 潜动作统一训练 (VLM 冻结)"] --> ST3["阶段 3: 目标机器人数据 SFT"]
```

图依据：论文 §4.1 Motus 架构 / Fig.1–2、§4.2 潜动作 / Fig.3、§4.3 三阶段训练 / Tab.1

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 203/571 |
| 分组 | 62 Joint WAM & Unified VLA-World Models |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2512.13030> |
| 项目页 | <https://motus-robotics.github.io/motus> |

## 核心机制（归纳）

视频和动作在训练时各有噪声时间步。推理固定动作时生成未来视觉，即世界模型模式。给定视觉转移时可以估计动作，即逆动力学模式。VLA 只需输出动作块，联合模式同时生成未来视觉与动作。

## 工程实践

- 使用有标签轨迹时，分别追踪不同机器人本体的动作维度和量纲。光流监督对应视觉运动，目标本体微调阶段才使用真实控制标签。
- 分开复核两类评估。附录的世界模型画质和逆动力学误差用于评价对应预测接口，闭环任务还需要观察实际任务成功率。

## 评测与指标

- 表 2 的 RoboTwin 2.0 平均成功率为 clean **88.66%**、randomized **87.02%**。无预训练对照为 **72.80%**、**77.00%**。
- 表 3 的 AC-One 与 Agilex-Aloha-2 指标按子任务给部分分，与 RoboTwin 2.0 的完整任务成功率分别解读。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **62 Joint WAM & Unified VLA-World Models** 分组逐条展开。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**Motus 的实验支持用视频与潜动作预训练增强目标机器人策略，同时用一组专家提供多种预测接口。**

- 比较策略时保留 clean 与 randomized 的评测条件。
- 对无标注视频追踪动作表示来源，对目标本体复现追踪真实动作标注。
- 阅读实机结果时核对部分得分和完整成功的定义。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant U as inference_example.py
  participant C as Motus 检查点
  participant M as Motus.inference_step
  participant V as Wan 视频模块
  participant A as 动作专家
  participant Q as 理解模块与联合注意力
  U->>C: 从 YAML 建模并载入指定检查点
  U->>M: 传入首帧、零状态、T5 嵌入和 VLM 输入
  M->>V: encode_video 将首帧固定为条件潜变量
  M->>M: 初始化视频与动作噪声
  loop 去噪步
    M->>Q: 提取理解特征并与视频、动作 token 交互
    Q->>M: 返回三模态交互后的 token
    M->>V: 从视频 token 计算速度场
    M->>A: 从动作 token 解码动作速度场
    M->>M: 用 Euler 更新视频与动作，并恢复首帧条件
  end
  M->>V: decode_video 解码未来帧
  M->>U: 返回预测帧和动作块
  U->>U: 保存帧网格并打印动作
```

以 Motus 官方单图联合推理示例为例。该脚本在没有机器人环境时构造零状态，保存预测帧拼图并打印动作样例。

> 核对依据（2026-12-07，静态阅读）：[`thu-ml/Motus@88f6fe30`](https://github.com/thu-ml/Motus/tree/88f6fe30c62af033874b0a2e48ad1cbdaf12cfdf) 的 [`INFERENCE.md`](https://github.com/thu-ml/Motus/blob/88f6fe30c62af033874b0a2e48ad1cbdaf12cfdf/INFERENCE.md)、[`inference/real_world/Motus/inference_example.py`](https://github.com/thu-ml/Motus/blob/88f6fe30c62af033874b0a2e48ad1cbdaf12cfdf/inference/real_world/Motus/inference_example.py)、[`inference/real_world/Motus/models/motus.py`](https://github.com/thu-ml/Motus/blob/88f6fe30c62af033874b0a2e48ad1cbdaf12cfdf/inference/real_world/Motus/models/motus.py)。

## 局限

论文的跨平台结果依赖目标机器人微调。光流潜动作记录的是图像中的运动证据，可能混入视角变化或背景运动。复核报告时，分别对照不同预测模式的数据和指标。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)
- 后继演进：[Motus2](./paper-motus2.md)（GWM 三接口 + MBRL）；产品级 WAM：[Motubrain](./paper-motubrain.md)

## 参考来源

- [Motus 官方源码归档](../../sources/repos/thu-ml-motus.md)

- [一手资料归档](../../sources/papers/motus_arxiv_2512_13030.md)

- [`sources/papers/sun_awesome_wm_2512_13030_motus-a-unified-latent-action-world-mode.md`](../../sources/papers/sun_awesome_wm_2512_13030_motus-a-unified-latent-action-world-mode.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2512.13030>
- [arXiv PDF](https://arxiv.org/pdf/2512.13030)：已通读方法部分（实验与附录以略读为准）：摘要、§4.1–§4.3 及 §5 实验设定开头

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2512.13030)
