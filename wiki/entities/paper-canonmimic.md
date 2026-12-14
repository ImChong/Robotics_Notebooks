---
type: entity
project_id: canonmimic
arxiv: "2612.17317"
project: https://canonmimic.github.io/
status: complete
updated: 2026-12-14
tags: [paper, humanoid, motion-tracking]
original:
  - ../../sources/papers/canonmimic_arxiv_2612_17317.md
sources:
  - ../../sources/papers/canonmimic_arxiv_2612_17317.md
related:
  - ../methods/whole-body-motion-tracking.md
  - ../tasks/humanoid-locomotion.md
summary: "把不同人形机器人的观测、动作和机体描述映射到一致的物理约定，再训练形态条件跟踪器。"
---

# CanonMimic：统一跨人形机体的零样本动作跟踪接口 | CanonMimic: A Canonical Interface for Zero-Shot Motion Tracking on Unseen Humanoids

Gaoxiang Zhao、Geng Chen、Lingjie Liu（宾夕法尼亚大学）。arXiv v1，2026 年 12 月 10 日提交、12 月 11 日列入 cs.RO。

## 一句话定义

把不同人形机器人的观测、动作和机体描述映射到一致的物理约定，再训练形态条件跟踪器。

## 英文缩写速查

| 缩写 | 英文全称 | 本文含义 |
|---|---|---|
| WBC | Whole-Body Control | 面向多种人形机体的全身运动控制 |

## 为什么重要

不同机器人对同一政策输出可能用不同关节缩放、零位和坐标原点，造成训练数据里接口差异与真实动力学纠缠。

## 核心机制

统一动作缩放、骨盆观测和髋中点基座，再用腿长与重量归一化机体描述；用程序化变体和可微世界模型训练共享策略。

```mermaid
flowchart LR
    A["机体与动作参考"] --> B
    B["规范化接口"] --> C
    C["形态条件策略"] --> D
    D["还原本机关节目标"]
```

## 实验与评测

表 II 在 16 种留出仿真机体上测试每种 9,049 条可重定向片段；三种子均值 94.4%，同样用 300 个训练机体的形态条件基线为 69.9%。项目页 98.5% 是八种机体 × 9,049 段动作（共 72,392 对）、40,000 次更新的单种子结果，与表 II 不是同一实验。浏览器 WebGL 演示加载约 70 MB，仅用于体验仿真，不是公开训练代码或可独立下载的策略发布。

## 与对照方法比较

先固定机体池和训练预算再比较有无规范接口；这与增加不同质量、拓扑机体等域随机化不是同一改动。

## 工程实践与局限

全为仿真；交互演示可访问，公开训练代码与权重未核实。移植时需单独校验动作单位、轴向和力矩限幅。

## 结论

迁移跟踪器前先统一观测和动作约定，再验证机体差异；论文的留出机体对照衡量的是仿真泛化。

## 关联页面

- [Whole-Body Motion Tracking · 人形全身动作跟踪](../methods/whole-body-motion-tracking.md)
- [Humanoid Locomotion (人形机器人移动)](../tasks/humanoid-locomotion.md)

## 参考来源

- [原文核对归档](../../sources/papers/canonmimic_arxiv_2612_17317.md) · [arXiv v1](https://arxiv.org/abs/2612.17317v1) · [PDF](https://arxiv.org/pdf/2612.17317v1) · [HTML](https://arxiv.org/html/2612.17317v1) · [作者资料](https://canonmimic.github.io/)

## 推荐继续阅读

先对照原文规范接口、表 II、限制段，再检验本地输入、控制接口及测量口径是否与原文一致。
