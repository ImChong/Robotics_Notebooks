---
type: entity
tags:
  - paper
  - manipulation
  - force-control
  - audio
  - video-generation
  - zero-shot
status: complete
updated: 2027-01-02
arxiv: "2609.19137"
related:
  - ../tasks/manipulation.md
  - ../methods/imitation-learning.md
  - ../concepts/contact-rich-manipulation.md
  - ./paper-fetch-my-beer.md
  - ../overview/constraint-control-11-papers-technology-map.md
original:
  - ../../sources/papers/dreaming-sound-of-contact_arxiv_2609_19137.md
sources:
  - ../../sources/papers/dreaming-sound-of-contact_arxiv_2609_19137.md
  - ../../sources/sites/dreaming-sound-of-contact.md
  - ../../sources/blogs/wechat_embodied_station_11_papers_constraint_control_2026-09-20.md
summary: "Dreaming the Sound of Contact（arXiv:2609.19137）：Seedance 2.0 联合生成视频与音频；视频得运动轨迹，音频响度构造期望力曲线，1 kHz 阻抗+力调节闭环执行；四类任务 40 次试验力感知 90% vs 运动学 20%。"
authors:
  - "Guanhua Ji"
  - "Tianyu Li"
  - "Dayoon Suh"
  - "Yuqian Zhang"
  - "Boyan Zhang"
  - "Nadia Figueroa"
---

# Dreaming the Sound of Contact（梦见接触的声音）：用音视频生成进行零样本力感知操作与数据生成（arXiv:2609.19137）

**Dreaming the Sound of Contact**（*Dreaming the Sound of Contact: Leveraging Video and Audio Generation for Zero-Shot Force-Aware Manipulation and Data Generation*，[arXiv:2609.19137](https://arxiv.org/abs/2609.19137)，[项目页](https://dreamingcontactsound.github.io/)）来自 [具身智能小站 11 篇盘点](../../sources/blogs/wechat_embodied_station_11_papers_constraint_control_2026-09-20.md)（2026-09-20）。

> 署名核对（2027-01-02）：[arXiv:2609.19137v2 作者元数据](https://arxiv.org/abs/2609.19137v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

**Seedance 2.0 联合生成视频与音频；视频得运动轨迹，音频响度构造期望力曲线，1 kHz 阻抗+力调节闭环执行；四类任务 40 次试验力感知 90% vs 运动学 20%。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| DP | Diffusion Policy | 扩散策略模仿学习 |
| EE | End-Effector | 末端执行器 |
| SAM | Segment Anything Model | 分割与音频分离模块族 |
| Zero-Shot | Zero-Shot | 无任务特定训练直接执行 |

## 为什么重要

- 擦拭、剥离、按压等任务正确轨迹不等于正确接触力；视频生成只显示「去哪」不显示「多用力」。
- 公开论文及演示入口；未核实本文完整可运行实现或数据下载。
- 与 [11 篇技术地图](../overview/constraint-control-11-papers-technology-map.md) 中同类工作可横向对照。

## 流程总览

```mermaid
flowchart TD
    IN["输入：初始 RGB I0 + 深度 D0 + 相机位姿 ᵇT꜀ + 任务提示 p"] --> GEN["Seedance 2.0 视频+音频生成<br/>仅用 I0 与 p，相机固定、强调接触声"]
    GEN --> VID["生成视频 V"]
    GEN --> AUD["同步音频 A"]
    subgraph VIS["视觉通路（III-B 2–3, 5）"]
        VID --> SEG["MolmoPoint 定位两个接触实体 → SAM 2 掩码传播"]
        SEG --> TRK["TAPIP3D 深度估计与 3D 点跟踪"]
        D0["D0 传感器深度"] --> CAL["首帧 RANSAC 线性拟合<br/>标定预测深度的尺度与偏移"]
        TRK --> CAL
        CAL --> RIG["夹爪 3D 点刚体配准 → 相机系相对位姿<br/>经 ᵇT꜀ 变换到基座系，叠加到机器人初始末端位姿"]
        CAL --> DIR["夹爪-物体点云最近邻向量<br/>距离小于 d_th 才有接触，平均得力方向 d_t"]
    end
    subgraph AUDP["音频通路（III-B 4）"]
        AUD --> SA["SAM-Audio 文本提示分离接触声"]
        SA --> LUFS["逐帧响度 LUFS → 丢弃低能量帧<br/>相对响度比 r_t"]
        LUFS --> MAG["min-max 归一化到 [F_min, F_max]<br/>得期望力 F_t*"]
    end
    RIG --> TRAJ["力感知轨迹 {x_t, d_t, F_t*}"]
    DIR --> TRAJ
    MAG --> TRAJ
    TRAJ --> EXE["III-C 执行（Franka Panda）<br/>1 kHz 笛卡尔阻抗控制 + 50 Hz 力调节<br/>沿接触方向积分虚拟目标位移 δ 跟踪 F*"]
    EXE -.->|"IV-D：成功 rollout 作为示教"| DP["CNN Diffusion Policy 训练<br/>（无力输入 / 带力输入两种变体）"]
```

图依据：论文 §III（A–C）与 Fig. 2、式 (1)–(14)；IV-D 数据生成用法

## 核心原理

| 项 | 内容 |
|----|------|
| **arXiv** | [2609.19137](https://arxiv.org/abs/2609.19137) |
| **开源** | 未核实可运行实现 |
| **要点** | MolmoPoint+SAM2+TAPIP3D 从视频得 EE 路径；SAM-Audio 分离接触声并映射响度→力曲线；Franka 力调节闭环。 |
| **文内指标** | 四类任务共 40 次：力感知流程 36/40 vs 运动学 8/40；Diffusion Policy 数据引擎 34/40（含力输入）vs 29/40。 |

## 源码运行时序图

**不适用。** 公开论文及演示入口；未核实本文完整可运行实现或数据下载。


## 实验与评测

- §IV-A、表 I：在 Franka Panda 上，四种任务各用 10 个不同生成视频提取的轨迹；相同轨迹分别做有力调节和无力调节对照。有力调节白板擦拭 10/10、胡萝卜削皮 9/10、巧克力盒堆放 9/10、按灯开关 8/10；运动学对照为 0/10、5/10、3/10、0/10。触发 20 N 保护停机计失败。
- §IV-B、表 II：同一轨迹改用 15 N 常值与上限 15 N 的音频形变力曲线，擦拭为 2/10 对 10/10；10 N 常值仍有 8/10，不能把收益归因于精确跟踪某条唯一正确的力曲线。
- §IV-C：合成锤击对中 18/20 次保留提示中的相对力度排序，检验的是生成音频排序，不是音频测力标定。
- §IV-D、表 III：每任务保留 50 条成功真机 rollout 训练任务专用 Diffusion Policy；加入接触力观测后测试从 29/40 增至 34/40。两路模型都只输出末端位姿，不能与前述零样本力调节执行混为一谈。

## 对比

| 对照维度 | 本文方案（力感知音视频生成闭环） | 对照基线 / 消融 | 论文实测差异（§IV） |
|---|---|---|---|
| **零样本执行（表 I）** | 轨迹 + 音频力曲线 + 1 kHz 阻抗/50 Hz 力调节 | 同轨迹仅运动学执行（无力调节） | 四类任务 40 次总计 **36/40 (90%)** vs **8/40 (20%)**（白板擦拭 10/10 vs 0/10、削皮 9/10 vs 5/10、堆放 9/10 vs 3/10、按开关 8/10 vs 0/10） |
| **目标力曲线（表 II）** | 音频相对响度归一化曲线（上限 15 N） | 15 N 常值力 / 10 N 常值力 | 白板擦拭 **10/10** vs 15 N 常值 **2/10**、10 N 常值 **8/10** |
| **数据引擎训练（表 III）** | 成功 rollout 训练带力输入 Diffusion Policy | 无力输入 Diffusion Policy | 四类任务测试 **34/40** vs **29/40**（两路策略均仅输出末端位姿） |

## 结论

**音视频生成中的接触声响度可作为零样本力调节与数据生成的有效有界目标力代理，但仍受限于固定场景假设与音频分离精度。**

- 擦拭、削皮、按压等接触丰富任务中，仅凭视频提取几何轨迹（20%）远远不够，叠加 1 kHz 阻抗 + 50 Hz 力调节闭环可将零样本成功率提升至 90%（表 I）。
- 10 N 常值力在擦拭上也可达 8/10（表 II），说明收益来自「有界力调节防止触发 20 N 保护停机」，不能过度解读为音频精确反演了唯一物理力曲线。
- 将成功 rollout 喂给带力观测的 Diffusion Policy 可改善模仿效果（34/40 vs 29/40），但复现时须区分开环末端位姿输出与零样本力调节闭环。
- 官方尚未核实公开可运行实现或数据下载，且生成与轨迹提取阶段不支持在线场景变化。

## 工程实践

重现时区分 1 kHz 阻抗环和 50 Hz 力调节环；把声音形成的目标力、Franka 从关节力矩估计的接触力与保护停机事件分别记录。测试阶段应保留失败样本，不只比较成功回合中的力曲线。

## 局限

SAM-Audio 可能保留无关声响，响度仅是有界目标力的代理。论文的真实数据来自同一平台；生成与轨迹提取阶段要求场景保持不变，不支持在线场景变化。

## 关联页面

- [manipulation](../tasks/manipulation.md)
- [imitation-learning](../methods/imitation-learning.md)
- [contact-rich-manipulation](../concepts/contact-rich-manipulation.md)
- [paper-fetch-my-beer](./paper-fetch-my-beer.md)

## 参考来源

- [dreaming-sound-of-contact_arxiv_2609_19137.md](../../sources/papers/dreaming-sound-of-contact_arxiv_2609_19137.md)
- [wechat_embodied_station_11_papers_constraint_control_2026-09-20.md](../../sources/blogs/wechat_embodied_station_11_papers_constraint_control_2026-09-20.md)
- [arXiv:2609.19137](https://arxiv.org/abs/2609.19137)
- [arXiv PDF v2](https://arxiv.org/pdf/2609.19137v2)：已核对全文 §I–V、图 1–6、表 I–III、式 (1)–(14) 与附录的通用/逐任务生成提示。

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2609.19137)
- [项目页](https://dreamingcontactsound.github.io/)

