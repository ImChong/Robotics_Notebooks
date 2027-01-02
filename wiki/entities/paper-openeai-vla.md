---
type: entity
tags:
  - paper
  - vla
  - hardware
  - teleoperation
  - low-cost-arm
status: complete
updated: 2027-01-02
arxiv: "2606.03392"
code: https://github.com/sii-research/ORoboSoul
related:
  - ../methods/vla.md
  - ./paper-pi0.md
  - ./lerobot.md
  - ../tasks/manipulation.md
  - ../overview/embodied-frontier-algorithms-technology-map.md
sources:
  - ../../sources/papers/openeai-vla_arxiv_2606_03392.md
  - ../../sources/repos/openeai_vla.md
  - ../../sources/blogs/wechat_robot_engineer_embodied_frontier_algorithms_2026-09-23.md
summary: "OpenEAI-VLA（arXiv:2606.03392）：开源 6+1 DoF OpenEAI-Arm + Qwen3-VL-4B Diffusion Transformer VLA；两阶段仅用公开数据集预训练/后训练，对标 π₀ 成功率。"
original:
  - ../../sources/papers/next500-20261212-rank-301.md
authors:
  - "Jinyuan Zhang"
  - "Luoyi Fan"
  - "Leiyu Wang"
  - "Yeqiang Wang"
  - "Yicheng Zhu"
  - "Cewu Lu"
  - "Nanyang Ye"
---

# OpenEAI-VLA（arXiv:2606.03392）

**OpenEAI-VLA**（*OpenEAI-Platform: An Open-source Embodied Artificial Intelligence Hardware-Software Unified Platform*，[arXiv:2606.03392](https://arxiv.org/abs/2606.03392)，[代码](https://github.com/sii-research/ORoboSoul)）来自 [机器人研发工程师 · 前沿算法盘点](../../sources/blogs/wechat_robot_engineer_embodied_frontier_algorithms_2026-09-23.md)。

> 署名核对（2027-01-02）：[arXiv:2606.03392v1 作者元数据](https://arxiv.org/abs/2606.03392v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

**开源 6+1 DoF OpenEAI-Arm + Qwen3-VL-4B Diffusion Transformer VLA；两阶段仅用公开数据集预训练/后训练，对标 π₀ 成功率。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| OpenEAI | Open-source Embodied AI | 本文硬件–软件统一平台 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| DoF | Degrees of Freedom | 自由度 |
| VLM | Vision-Language Model | 视觉–语言骨干 |

## 工程实践

平台材料可复现性与动作成功率是独立问题，须固定桌面任务版本与采集本体。

## 局限与风险

平台材料可复现性与动作成功率是独立问题，须固定桌面任务版本与采集本体。

## 为什么重要

- VLA 复现卡在专有数据与黑盒商业臂；OpenEAI 推硬件–软件–数据全链路开放。
- 开源结论：**待发布**（步骤 2.5，2026-09-23）。
- 与 [具身前沿算法技术地图](../overview/embodied-frontier-algorithms-technology-map.md) 同路线条目可横向对照。

## 流程总览

```mermaid
flowchart TD
    A[图像 + 语言指令] --> B[Qwen3-VL-4B Instruct<br/>图像/文本 token 化]
    Q[可学习 query 序列 q<br/>固定长度 M] --> B
    B --> C[取 query 对应的末层隐状态 h_q<br/>固定带宽条件嵌入]
    C --> D["Action Expert：18 层 DiT 式动作头<br/>输入：加噪动作块 + 机器人状态 s_t + h_q"]
    S[机器人本体状态 s_t] --> D
    D --> E[条件流匹配速度场 v_θ<br/>去噪得到连续动作块]
    E --> F[dataset adapters<br/>适配具体本体动作空间]
    F --> G[VLA 输出离散关节位置关键点]
    G --> H[三点滚动 Bézier 动作块插值<br/>当前 / 下一 / 再下一关键点，有限差分得速度与加速度]
    H --> I[FF-PID：PID + 动力学前馈补偿]
    I --> J[OpenEAI-Arm 关节执行]
    T[Open X-Embodiment] -.预训练：L_EM，VLM 冻结.-> D
    M[少量人类示范 + COCO / VQA-v2 / PixMo-Points] -.微调共训：L = λ_EM·L_EM + λ_VLM·L_NTP.-> B
```

图依据：论文 §3 Policy Design / Fig.2、§5 Control Design。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2606.03392](https://arxiv.org/abs/2606.03392) |
| **开源** | **待发布** |
| **要点** | MDH 优化臂结构 + 动力学补偿 PID + rolling action-chunk 插值；VLM 骨干 + 生成式 action head；统一数据转换管线。 |
| **文内指标** | 四任务真机；OpenEAI-Arm 在同策略下优于两款商业 6+1 臂（作者报告）。 |


## 源码运行时序图

**不适用**（入库日 2026-09-23：OpenEAI-VLA 为策略或 WAM 训练栈，以论文/仓库 README 训练–推理入口为准；非单一可运行管线时序图）。


## 实验与评测

- 四任务真机；OpenEAI-Arm 在同策略下优于两款商业 6+1 臂（作者报告）。
- **读法：** 索引级摘要；逐项 baseline 以原文 PDF 为准。

## 与其他工作对比

| 维度 | OpenEAI-VLA（本页） | [π₀](./paper-pi0.md) | 仅开源软件栈的 VLA |
|------|----------------------|------------------------|---------------------|
| 覆盖范围 | **硬件 + 软件一体**：OpenEAI-Arm（6+1 DoF）+ VLA | 策略与模型 | 仅模型/训练代码 |
| 数据来源 | 两阶段训练 **仅用公开数据集** | 自有大规模数据 + 公开数据 | 视项目而定 |
| 动作侧 | Qwen3-VL-4B 骨干 + Diffusion Transformer 动作头 + rolling action-chunk 插值 | 流匹配动作专家 | 视项目而定 |
| 复现门槛 | 需复刻臂体；软件侧 **待发布** | 需算力与数据 | 取决于权重是否放出 |

- **「仅用公开数据集就对标 π₀」是本文最值得核的一条：** 若成立，它把 VLA 的门槛从 **私有数据** 移到 **工程实现**；但这属作者报告，且代码 **待发布**，在第三方复现前应当作 **待验证** 而非既成结论。
- **硬件比较的口径：** 「OpenEAI-Arm 在同策略下优于两款商业 6+1 臂」比的是 **同一策略换本体**，衡量的是机械/控制侧（MDH 优化 + 动力学补偿 PID），与模型能力无关，不要合并进 VLA 的成绩单。
- **逐项数值：** 四任务真机成功率与各 baseline **以 [原文 PDF](https://arxiv.org/abs/2606.03392) 为准**；本页为索引级摘要。

## 结论

**OpenEAI 是「低成本臂 + 小数据 VLA」复现参考；论文写 codes 录用后发布，入库日以 ORoboSoul 分支为准。**

1. 开源边界：**待发布** — 以项目页/仓库实际链接为准（入库日 2026-09-23）。
2. 核心机制：MDH 优化臂结构 + 动力学补偿 PID + rolling action-chunk 插值；VLM 骨干 + 生成式 action head；统一数据转换管线。…
3. 部署前核对硬件栈与评测协议，勿直接横比公众号摘录数字。

## 关联页面

- [vla](../methods/vla.md)
- [paper-pi0](./paper-pi0.md)
- [lerobot](./lerobot.md)
- [manipulation](../tasks/manipulation.md)

## 参考来源

- [openeai-vla_arxiv_2606_03392.md](../../sources/papers/openeai-vla_arxiv_2606_03392.md)
- [wechat_robot_engineer_embodied_frontier_algorithms_2026-09-23.md](../../sources/blogs/wechat_robot_engineer_embodied_frontier_algorithms_2026-09-23.md)
- [arXiv:2606.03392](https://arxiv.org/abs/2606.03392)
- [arXiv PDF](https://arxiv.org/pdf/2606.03392)：已通读方法部分（实验与附录以略读为准）：Policy Design（模型架构与两阶段训练）、Hardware Design（概览）、Control Design、Fig.1/Fig.2

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2606.03392)
- [代码](https://github.com/sii-research/ORoboSoul)



## 一手证据核对：表 1、3–5 与硬件数据

OpenEAI-Platform 同时介绍开放硬件、采集数据与策略；表 3 固定 OpenEAI-Arm 采集的桌面任务，表 4–5 另评插值与架构。

平台材料可复现性与动作成功率是独立问题，须固定桌面任务版本与采集本体。

- [原文核对归档](../../sources/papers/next500-20261212-rank-301.md)。
