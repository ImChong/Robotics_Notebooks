---
type: entity
title: "CoSiT：真实到仿真再到真实的机器人操作 / Construct, Simulate, and Transfer"
project_id: cosit
arxiv: "2612.34071"
project: https://cyw-3d.github.io/projects/CoSiT/
tags: [paper, real2sim, simulation, manipulation, world-models, agent]
status: complete
updated: 2026-12-23
summary: "以物理代理约束视频渲染，在重建仿真中试错，把策略的成功失败记录带入真机而不更新策略权重。"
sources:
  - ../../sources/papers/cosit-arxiv-2612-34071.md
  - ../../sources/repos/cosit.md
  - ../../sources/sites/cosit.md
original:
  - ../../sources/papers/cosit-arxiv-2612-34071.md
related:
  - ../methods/generative-world-models.md
  - ../methods/sim2real-transfer-workflow.md
  - ../tasks/manipulation.md
  - ./paper-llscenes.md
---

# CoSiT：真实到仿真再到真实的机器人操作

[论文](https://arxiv.org/abs/2612.34071) · [项目主页](https://cyw-3d.github.io/projects/CoSiT/) · [公开实验资料仓库](https://github.com/cyw-3d/CoSiT)

## 一句话定义

CoSiT 在物理引擎算出的机器人与物体交互轨迹之上生成写实多视角视频，让冻结 VLM 策略在仿真中积累试错经验，再以该记录为上下文在真实机器人上决策。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| VLM | Vision-Language Model | 视觉语言模型 |
| VAE | Variational Autoencoder | 视频潜表示编码器 |
| URDF | Unified Robot Description Format | 机器人模型描述 |
| LPIPS | Learned Perceptual Image Patch Similarity | 感知图像距离 |

## 为什么重要

单用视频预测可能把失败抓取渲染成成功，单用物理引擎也可能因视觉域差距让策略认不出接触。将物理和渲染解耦，既可改变仿真初态，又可减少视觉域差。

## 核心信息

| 字段 | 内容 |
|---|---|
| 作者 | Yongwei Chen、Zexin He、Zhi Hou、Xingang Pan |
| 研究机构 | 南洋理工大学（Nanyang Technological University，S-Lab）、ACE Robotics |
| 发表 | 2026-12-21，arXiv v1 |
| 开放范围 | 官方仓库公开实验 CSV、评估配置、示例 manifest 与项目视频；完整代码、权重和训练数据下载入口未见 |

## 核心机制

1. Construct：VLM 从图像或视频写场景构建代码，导入 URDF，估计物体几何、位姿和物理参数。有录像及机器人记录时，通过短段后全序列重放拟合质量、摩擦、刚度等参数；只有图像时是初值估计。
2. Simulate：物理引擎执行新动作，三路简化 RGB proxy（两个外部相机及腕相机）经 VAE 编码，在每步去噪和带噪目标潜变量沿通道拼接；三路按固定顺序横向拼图。Flow matching 拟合噪声与目标的差。固定首帧锚点每个视图双边上采样 2 倍，空间 token 4 倍；多级滚动记忆 1/2/16 潜帧，patch 分别为 (1,2,2)、(2,4,4)、(4,8,8)。每个生成窗 33 帧，生成潜变量反馈到历史。
3. Transfer：换初态重置仿真和视频历史，保留探索上下文。真机仍以现场新观测和试错记录生成动作段，策略权重保持冻结；不是把仿真轨迹直接开环回放到实物。

### 流程总览

```mermaid
flowchart LR
  src["真实场景图像或录像 + URDF + 标定"] --> build["VLM 构建物理场景"]
  build --> phys["物理引擎计算真实交互代理"]
  agent["冻结 VLM 策略"] -->|动作段| phys
  phys --> proxy["三路视频代理"]
  proxy --> render["VAE + Flow Matching 渲染器"]
  anchor["初始外观锚点 + 滚动记忆"] --> render
  render -->|最新观察| agent
  agent --> record["成功、失败及恢复记录"]
  record --> real["真机同一策略 + 真实相机反馈"]
```

## 数据与训练

DROID 记录配对 Blender 动画重建：机器人关节按记录重放，物体估计轨迹用插值和抓持相对约束，不是全量动力学重放。保持三机位图与时间同步（15 fps），审查错误抓取、掉落和事件时序；真实失败样本仍保留。共有 3,944 episode、819 scene groups、1,358,436 同步时刻（25.16 小时）；scene-disjoint 训练 3,753（778 groups）、测试 191（41 groups）。真实成功/失败 2,804/1,140 条。

## 评测与指标

| 指标（191 测试 episode，全 AR） | CoSiT | 参考对照 |
|---|---:|---:|
| PSNR | 20.49 dB | GigaWorld 18.46 |
| LPIPS | 0.1622 | GigaWorld 0.2012 |
| JEPA 相似度 | 0.9022 | GigaWorld 0.8835 |
| 轨迹分数 | 54.99 | Cosmos 40.80 |

视频帧级指标按照 episode 平均，三路等权。轨迹分数为归一化像素 SAM3 跟踪的 FastDTW 距离倒数，不是任务成功率。单窗口有真实历史输入，CoSiT 不在全部六指标最优。消融 RGB proxy 相比仅机器人 proxy 的 LPIPS 0.1022→0.0916，单窗口下降 10.4%；全 AR 0.1861→0.1698。

## 真机探索条件对比

| 真机任务（无记录 → CoSiT） | 动作段数 | 有效执行时间 s |
|---|---|---|
| 毛巾擦溢液 | 61→15 | 453.1→302.0 |
| 放浣熊玩偶 | 15→8 | 132.8→58.2 |
| 推箱入缝 | 24→8 | 270.2→170.8 |
| 立起瓶子 | 21→15 | 173.1→90.1 |
| 合计 | 121→46 | 1,029.2→621.1 |

每任务每条件**仅一次**；不含探索和场景重置时间，CoSiT 瓶子用时只计机械臂运动。物理引擎基线推箱未完成（390 段/988.7 s 截止）；使用真机探索经验参考为 32 段/202.9 s。不能从这四个配对推导鲁棒成功率、平均部署总耗时或成本。

## 工程实践

数据验收可以借鉴附录 E：分别保留匹配事件的时间误差最大值、夹爪相对物体位移误差 Q95/像素物体直径、0.2 秒持握内相对位移变化误差 Q95/直径，以及未观察或缺失事件的覆盖率。视频预测不能替代独立物理接触验证，需保存实际观察与执行回执。

### 源码运行时序图

**不适用**：官方仓库含 evaluation.yaml、统计 CSV 与三个抓取案例的帧数、文件校验值；不是可执行策略/视频训练或部署代码。未运行模型或真机。

## 局限与风险

结果有估计物理参数偏差与生成视频幻觉，两者都会污染推理记录。新布局通过初态变化可重用场景，不表示任意环境已泛化。

## 结论

**CoSiT 是面向上下文迁移的 Real2Sim2Real 框架**，最有价值的是把物理结果、视频表现和真实执行日志切开，验收中亦需分开测量。

## 关联页面

- [生成式世界模型](../methods/generative-world-models.md)
- [Sim2Real 迁移工作流](../methods/sim2real-transfer-workflow.md)
- [操作任务](../tasks/manipulation.md)
- [LLScenes：可编辑几何场景上游](./paper-llscenes.md)
- [Real2Sim 纵深路线](../../roadmap/depth-real2sim.md)

## 参考来源

- [论文全文摘录](../../sources/papers/cosit-arxiv-2612-34071.md)
- [官方仓库核对](../../sources/repos/cosit.md)
- [项目主页核对](../../sources/sites/cosit.md)

## 推荐继续阅读

[原文 §4–5 与附录 A–F](https://arxiv.org/html/2612.34071v1)。
