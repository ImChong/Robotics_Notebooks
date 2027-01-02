---
type: entity
tags:
  - paper
  - autonomous-driving
  - end-to-end
  - vlm
  - planning
  - hust
status: complete
updated: 2027-01-02
venue: "arXiv 2024"
arxiv: "2410.22313"
code: https://github.com/hustvl/Senna
related:
  - ../overview/e2e-autonomous-driving-top10-algorithms.md
  - ../overview/autonomous-driving-core-algorithms-series.md
  - ../methods/generative-world-models.md
  - ./paper-s-squared-vla.md
  - ./paper-m4world.md
  - ../methods/vla.md
original: ../../sources/papers/health-next200-125-senna.md
sources:
  - ../../sources/papers/health-next200-125-senna.md
  - ../../sources/blogs/wechat_shenlan_ai_ad_e2e_top10.md
  - ../../sources/papers/e2e_ad_senna.md
  - ../../sources/repos/hustvl_senna.md
summary: "Senna（arXiv:2410.22313，arXiv 2024）：Senna-VLM 输出自然语言高层决策，Senna-E2E 在该条件下做精确数值轨迹——让语言模型做常识、专用网络做几何。 开源：已开源。"
authors:
  - "Bo Jiang"
  - "Shaoyu Chen"
  - "Bencheng Liao"
  - "Xingyu Zhang"
  - "Wei Yin"
  - "Qian Zhang"
  - "Chang Huang"
  - "Wenyu Liu"
  - "Xinggang Wang"
---

# Senna（Senna: Bridging Large Vision-Language Models and End-to-End Autonomous Driving · arXiv:2410.22313）

**Senna**（*Senna: Bridging Large Vision-Language Models and End-to-End Autonomous Driving*，[2410.22313](https://arxiv.org/abs/2410.22313)，arXiv 2024）由 **华中科技大学 hustvl（HUST）等** 提出，收录于深蓝AI《端到端自动驾驶：十大前沿算法盘点》**决策与控制解耦** 线索代表作。



> 署名核对（2027-01-02）：[arXiv:2410.22313v1 作者元数据](https://arxiv.org/abs/2410.22313v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

Senna-VLM 输出自然语言高层决策，Senna-E2E 在该条件下做精确数值轨迹——让语言模型做常识、专用网络做几何。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Senna | Senna VLM–E2E Driving | VLM 决策与 E2E 数值规划解耦框架 |
| VLM | Vision-Language Model | 高层语义决策大脑 |
| E2E | End-to-End | 数值轨迹小脑 |
| LLaVA | Large Language and Vision Assistant | 常见 VLM 基座依赖 |
| nuScenes | nuScenes Dataset | 微调与评测集 |

## 为什么重要

- 直接让 VLM 回归方向盘/XY 轨迹误差大；解耦是当前务实工程解。
- 在 DriveX 预训练 + nuScenes 微调设定下，盘点称规划误差降约 **27.12%**、碰撞率降约 **33.33%**（以论文为准）。
- 与 DriveVLM 的 CoT、EMMA 的一切皆语言形成「VLM 如何接入控制」对照三角。

## 核心信息

| 字段 | 内容 |
|------|------|
| **机构** | 华中科技大学 hustvl（HUST）等 |
| **arXiv** | [2410.22313](https://arxiv.org/abs/2410.22313) |
| Venue | arXiv 2024 |
| **演进线索** | 决策与控制解耦 |
| **开源** | **已开源** — [`hustvl/Senna`](https://github.com/hustvl/Senna) |
| **指标索引** | DriveX 预训练 + nuScenes 微调；盘点给出误差/碰撞率相对降幅（核对原表）。 |

## 核心原理

### 双模块

| 模块 | 角色 |
|------|------|
| **Senna-VLM** | 多视角图像 → 自然语言高层决策（如「红灯，直行减速停车」） |
| **Senna-E2E** | 以 VLM 决策为条件 → 精确数值轨迹 |

### 流程总览

```mermaid
flowchart LR
  Cam[多视角图像] --> VLM[Senna-VLM]
  VLM --> Dec[语言高层决策]
  Dec --> E2E[Senna-E2E]
  Cam --> E2E
  E2E --> Traj[数值轨迹]
```


## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant Data as DriveX / nuScenes
  participant Repo as hustvl/Senna
  participant VLM as Senna-VLM
  participant E2E as Senna-E2E
  participant Eval as 规划评测
  Data->>Repo: 预训练 / 微调数据
  Repo->>VLM: 训练语言决策
  Repo->>E2E: 条件轨迹训练
  VLM->>E2E: 高层决策条件
  E2E->>Eval: 轨迹指标
```

关键复现路径：[`hustvl/Senna`](https://github.com/hustvl/Senna)（依赖 LLaVA 等，见 README）。


## 实验与评测

| 维度 | 记录 |
|------|------|
| 数据 | DriveX 预训练 + nuScenes 微调 |
| 报告点 | 规划误差约 **-27.12%**、碰撞率约 **-33.33%**（盘点相对降幅） |
| 对照 | 直接让 VLM 回归轨迹的基线 |

## 与相邻路线对比

| 路线 | 相对 Senna | 取舍 |
|------|------------|------|
| [DriveVLM](./paper-drivevlm.md) | CoT 一体化更强 | 延迟与幻觉 |
| [EMMA](./paper-emma-waymo-e2e.md) | 统一语言空间 | 闭源 |
| 纯 E2E（VAD 等） | 无语言常识 | 长尾弱 |

## 工程实践

| 维度 | 记录 |
|------|------|
| 典型评测 | nuScenes / NAVSIM / Bench2Drive / Waymo Open（依论文） |
| 开源状态 | **已开源** — [`hustvl/Senna`](https://github.com/hustvl/Senna) |
| 复现入口 | https://github.com/hustvl/Senna |
| 工程关注点 | 延迟、帧间一致性、可解释中间量表征、与模块化栈的接口 |

## 结论

**Senna 把「VLM 出自然语言高层决策 + E2E 出精确数值轨迹」解耦——语言模型做常识、专用网络做几何，避免直接让 VLM 回归轨迹的大误差。**

1. **双模块解耦** — Senna-VLM 由多视角图像→自然语言高层决策（如「红灯，直行减速停车」）；Senna-E2E 以该决策为条件出精确数值轨迹。
2. **报告增益** — DriveX 预训练 + nuScenes 微调设定下，盘点称规划误差约 **-27.12%**、碰撞率约 **-33.33%**（以论文为准）。
3. **定位对照** — 与 DriveVLM 的 CoT、EMMA 的一切皆语言构成「VLM 如何接入控制」对照三角。
4. **开源** — `hustvl/Senna` 已开源，依赖 LLaVA 等基座。
5. **边界** — 决策语言空间设计不当会成条件信息瓶颈；两套模型的延迟与一致性需系统层调度；DriveX 等数据若不完全公开则复现受限。

## 局限与风险

- 决策语言空间设计不当会导致条件信息瓶颈。
- 两套模型的延迟与一致性调度需系统层设计。
- DriveX 等数据若不完全公开，复现会受限。

## 关联页面

- [e2e-autonomous-driving-top10-algorithms](../overview/e2e-autonomous-driving-top10-algorithms.md) — 十大盘点父节点
- [自动驾驶核心算法盘点专辑](../overview/autonomous-driving-core-algorithms-series.md) — 模块化栈姊妹篇
- [生成式世界模型](../methods/generative-world-models.md)
- [S²-VLA](./paper-s-squared-vla.md) — 驾驶 VLA / NAVSIM 对照
- [M⁴World](./paper-m4world.md) — 驾驶世界模型后继
- [VLA](../methods/vla.md)

## 参考来源

- [固定版本原文核对](../../sources/papers/health-next200-125-senna.md)

- [深蓝AI：端到端自动驾驶十大前沿算法盘点](../../sources/blogs/wechat_shenlan_ai_ad_e2e_top10.md)
- [e2e_ad_senna.md](../../sources/papers/e2e_ad_senna.md) — 论文 source
- arXiv: [2410.22313](https://arxiv.org/abs/2410.22313)
- [repos/hustvl_senna.md](../../sources/repos/hustvl_senna.md)

## 推荐继续阅读

- 论文 PDF：<https://arxiv.org/pdf/2410.22313.pdf>
- 官方代码：<https://github.com/hustvl/Senna>
- 项目页/博客：<https://github.com/hustvl/Senna>

## 原文核对：评测口径

表 III 单列 DriveX 验证集的低频轨迹选项，并注明复现 DriveVLM 与 Senna 使用同一视觉编码器和 LLM。

DriveX 验证集与 nuScenes 轨迹指标不是实车闭环安全评估。
