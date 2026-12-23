---
type: entity
project_id: trustloco
tags: [paper, quadruped, parkour, perceptive-locomotion, sim2real]
status: complete
updated: 2026-12-22
arxiv: "2612.23745"
venue: "AAAI 2027 Main Technical Track"
project: https://shengqianchen.github.io/TrustLoco/
code: https://github.com/ShengqianChen/TrustLoco
summary: "TrustLoco 按图像块筛掉可疑深度，再用本体历史做条件融合；全图失效时同一个 Go2-W actor 仍可爬台，但不能据此盲跳沟。"
original:
  - ../../sources/papers/trustloco_arxiv_2612_23745.md
sources:
  - ../../sources/papers/trustloco_arxiv_2612_23745.md
  - ../../sources/sites/trustloco.md
  - ../../sources/repos/trustloco.md
related:
  - ./extreme-parkour.md
  - ./paper-dreamwaq.md
  - ./paper-visir-parkour.md
  - ../methods/pie-perceptive-locomotion.md
  - ../tasks/stair-obstacle-perceptive-locomotion.md
---

# TrustLoco：按视觉可信度融合深度与本体感知的四足跑酷

**英文：** TrustLoco: Robust Quadrupedal Parkour via Trust-Aware Vision-Proprioception Fusion

## 一句话定义

深度坏在哪儿，就屏蔽哪儿；如果整帧都不可信，让**同一个策略**只读本体信息，不切换另一套控制器。

## 核心信息

- **团队：** 中国科学院自动化研究所（SKL-MAIS）、中国科学院大学人工智能学院、理想汽车、北京邮电大学。
- **作者：** Shengqian Chen、Zijie Zhao、Jifan Liu、Xiaoxu Wang、En Wang、Zhonghong Ye、Yuanheng Zhu、Dongbin Zhao、Guoxiong Wu、Chenfei Wang、Yifei Zhan。
- **论文：** 2026-12-15 arXiv v1；作者项目页标注 AAAI 2027 Main Technical Track。
- **平台：** Isaac Gym 4,096 并行环境；Unitree Go2-W、机载 Jetson Orin NX。

## 英文缩写速查

| 缩写 | 全称 | 用途 |
|---|---|---|
| VTE | Visual Trust Estimator | 判断哪些深度块可用 |
| TCF | Trust-Conditioned Fusion | 在可信条件下融合深度和本体 |
| SC-TS | Student-Centric Teacher–Student | 逐渐换成部署观测来训练共享策略 |
| MXD | Mean X-Displacement | 归一化平均前进距离，不等于成功率 |

## 为什么重要

部分遮挡时，整张深度图既不应该被全信，也不应该被全丢。保留完好区域能让策略继续提前看见障碍，而不必切到另一个控制器。

## 核心原理与方法

1. **VTE 先筛深度。** 在同一个图像位置的干净特征库里做最近邻比对，给每个 patch 打二值保留标记。另用深度自编码器的像素重建误差和梯度误差查整帧；论文的整帧阈值来自相机全遮挡样本。信任不是传感器安全证明。
2. **TCF 再融合。** 本体历史与可信掩码形成 query；注意力同时读能保留的深度块和本体特征，再用 GRU 汇聚成地形 latent。全屏蔽后不再读当前视觉块，但 GRU 历史不会因此自动清空。另一路历史编码提供适配 latent。
3. **SC-TS 同阶段训练。** 共享 actor 前期更多用特权高度扫描及动力学 latent，学生在所有环境学习；逐渐改由学生 latent 驱动 rollout，冻结扫描编码器作蒸馏目标。PPO 训练 actor/critic；学生通过随机不遮、局部遮、全遮模拟 VTE 的输出，不把线上 VTE 决策放进训练循环。

```mermaid
flowchart LR
  D["深度帧"] --> V["VTE：局部查异常、整帧查退化"]
  V --> M["可信深度和掩码"]
  H["本体历史"] --> F["TCF：注意力和 GRU"]
  M --> F
  H --> B["适配 latent"]
  F --> A["共享 actor"]
  B --> A
  O["当前 57 维观测"] --> A
  A --> U["16 维腿部位置和轮速动作"]
```

### 输入索引和运行频率

| 公开仿真代码中的索引（从 0 开始） | 内容 |
|---|---|
| 0–2 | 缩放后的机身角速度 |
| 3–4 | roll、pitch |
| 5 | 目标航向与当前航向之差 |
| 6 | 前进速度命令 |
| 7–8 | 非平地、平地标志槽，配置可关闭为零 |
| 9–24 | 16 个关节相对默认位置的偏差，轮关节对应槽置零 |
| 25–40 | 16 个缩放后的关节速度 |
| 41–56 | 上一步 16 维动作 |

源码历史长度为 10，训练环境拼接的 847 维还包含特权信息，**不是**真机传感器输入。57 维顺序来自 Go2W 仿真入口，不等同于未公开的 DDS 报文或镜像设备映射。论文报告 **actor 50 Hz、深度采集/VTE/TCF 10 Hz**；不是电机环频率。仿真动作含 12 个腿部目标和 4 个轮速目标，具体槽位按模型的关节顺序交织，不能把腿和轮假设为连续两段。

### 源码时序：训练与视觉校准

```mermaid
sequenceDiagram
  participant C as trustloco CLI
  participant R as Isaac Gym 和 PPO runner
  participant K as 本地 checkpoint
  participant B as Patch bank
  C->>R: train 创建 Go2W 环境并运行 ParkourCTS
  R->>K: 保存策略和深度自编码器
  C->>R: collect 用 checkpoint 采集干净深度
  R-->>C: 地形和难度分层的采集记录
  C->>B: calibrate 建库并用独立样本拟合局部阈值
  Note over C,B: 整帧 MSE 与梯度阈值需另行提供
```

仓库提供训练、采集、校准与 VTE 组件，未见可直接上 Go2-W 的整套部署程序、现成权重或原实验校准包。公开 VTE 代码还对整帧可靠性做时间平滑；不要把论文里“超过阈值”的描述直接当成真机一帧检测延迟。

## 评测

| 条件 | 作者报告的成功率 | 读数边界 |
|---|---:|---|
| 仿真 10 障碍逐级路线，视觉完整 → 全屏蔽 | 跳沟 **98.9% → 0%**；台阶 99.4% → 99.3%；楼梯 92.4% → 98.0% | 每类 512 rollouts、前进命令 1 m/s；不是单次跨障比例 |
| 仿真 Combined L3 | 完整版 66.5%；无 VTE 43.8%；无 TCF 59.4%；整帧 0/1 开关 29.0% | 同表的平均前进距离不是完成率 |
| Go2-W 0.80 m 爬台 | 清晰 20/20；局部退化 16/20；整帧退化 19/20 | 每条件 20 次；19/20 高于 16/20 不足以推出遮全更好 |
| Go2-W 0.90 m 跳沟 | 清晰 18/20；局部退化 17/20 | 没有全遮挡真机跳沟成功率 |
| 户外混合地形 | 作者展示约 500 m、12 分钟、不手动切控制器 | 含 0.65 m 岩石、湿土、高草及楼梯；无多路线重复通过率 |

## 结论

TrustLoco 让同一策略在深度退化时保留爬台能力，跨沟的起跳仍依赖可用的地形预览。

- 按清晰、局部退化和整帧退化三种条件验收，分别记录台阶、楼梯和沟槽的完整通过率。
- 在同一障碍路线复核分块拒绝与条件融合的消融，将完成率和前进距离分开报告。
- 将真机整帧退化的数据限定在 0.80 m 爬台条件，另行验收跨沟与故障响应。

## 对比

与 [PIE](../methods/pie-perceptive-locomotion.md) 一样，TrustLoco 在单阶段训练中学习部署用的感知表征；区别在于 TrustLoco 显式估计深度块可靠性，再以掩码控制它们是否参与融合。此处比较机制，不是跨平台性能排名。

## 工程实践

**失去深度仍能爬，不代表能盲跳。** 台阶可借接触反馈调整，沟边的起跳时机需要接触前的地形预览。用于平台验收时，建议先在仿真分别做清晰、部分遮挡和全遮挡三组，记录 mask、障碍类型、完整通过率与失败位置；不要用综合平均分为失去视觉后的跳沟背书。论文未把全陌生场景、所有相机故障或安全停机作为已经验证的能力。

## 局限

公开结果不支持把全遮挡下的跨沟当成可用能力，也没有独立硬件复测或机载故障反应时间测量。

## 关联页面

- [Extreme Parkour](./extreme-parkour.md)：典型特权教师到视觉学生的两阶段路线。
- [DreamWaQ](./paper-dreamwaq.md)：无视觉本体基线，对照全屏蔽后的能力边界。
- [ViSiR-Parkour](./paper-visir-parkour.md)：对照课程调度、双目深度与野外实机验证。
- [楼梯与障碍感知 locomotion](../tasks/stair-obstacle-perceptive-locomotion.md)：任务分类与评测入口。

## 参考来源

- [论文原文归档](../../sources/papers/trustloco_arxiv_2612_23745.md)
- [官方项目页与真机图表归档](../../sources/sites/trustloco.md)
- [公开训练及校准源码归档](../../sources/repos/trustloco.md)

## 推荐继续阅读

先读论文 §3.3–3.5，再对照 §4 表 1 和图 4：把局部拒绝、全局拒绝、实机条件分别看。随后对照仓库的校准和 runtime 组件检查缺失的部署参数。
