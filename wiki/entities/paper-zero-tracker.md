---
type: entity
project_id: zero-tracker
arxiv: "2612.05294"
project: https://zero-tracker.github.io/
tags: [paper, whole-body-control, motion-tracking, cross-embodiment, seu, sustech, polyu, szu, xjtu]
status: complete
updated: 2026-12-10
summary: "通过可达投影、Jacobian 双向传输和阻抗导纳，将一套人形全身追踪策略迁移到不同本体；v2 新增未见 G1 的 50 Hz 实机验证。"
original:
  - ../../sources/papers/zero-tracker_arxiv_2612_05294.md
sources:
  - ../../sources/papers/zero-tracker_arxiv_2612_05294.md
related:
  - ../methods/whole-body-motion-tracking.md
  - ../tasks/humanoid-locomotion.md
---

# Zero-Tracker：用双空间雅可比 Transformer 做零样本跨本体全身追踪｜Enabling Zero-Shot Cross-Embodiment Humanoid Whole-Body Tracking via Dual-Space Jacobian Transformers

## 一句话定义

共享策略协调九个人体参考锚点；目标机的显式运动学将锚点速度与关节速度、任务力与关节力矩联系起来，导纳再把力矩修正编码成位置伺服能执行的关节目标。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| FK | Forward Kinematics | 由关节状态求锚点姿态 |
| URDF | Unified Robot Description Format | 提供运动学、关节轴和链接等本体参数 |
| PD | Proportional–Derivative | 原厂位置电机伺服的控制形式 |
| MBRL | Model-Based Reinforcement Learning | 训练中由可微世界模型展开想象轨迹 |
| MPJPE | Mean Per-Joint Position Error | 本文按人类锚点参考统计位置误差 |

## 为什么重要

| 项 | 内容 |
|---|---|
| 机构 | 东南大学、南方科技大学、香港理工大学、深圳大学、深圳理工大学、西北工业大学、Primotion、西安交通大学 |
| 版本 | 2026-12-03 首发，2026-12-09 的 v2 新增真实 Unitree G1 部署 |

换机型时，肢段长度、质量与关节数量都会改变。Zero-Tracker 用显式 Jacobian 作为[全身追踪](../methods/whole-body-motion-tracking.md)的跨本体接口，不让网络将动作意图绑到所有机器共享的一套固定关节槽。对[人形行走](../tasks/humanoid-locomotion.md)而言，执行时仍要使用实时本体反馈，不只是离线姿态重定向。

## 核心原理

1. **归一化（§3.1）：** 从本体描述建立九个锚点的连杆映射，按肢段长度归一化位移、用 Froude 尺度处理速度，并统一关节轴符号。
2. **KinNet（§3.2）：** 从名义站姿迭代修正锚点误差，以 Jacobian 转置将误差传回关节，结合 Gramian 与关节限位更新；参考速度在当前帧的切空间求得，而不是对两帧已投影姿态做差。
3. **DynNet（§3.3）：** 质心、锚点和可变数量的关节分别编码。任务力用 Jacobian 转置拉回关节；Gramian 引导关节协调，Jacobian 再将关节变化推到任务空间。转置对应虚功配对，不是求逆。
4. **阻抗与导纳（§3.4）：** 组合任务误差、虚拟力、自适应刚度阻尼、支撑及关节修正，再用逆刚度偏移编码成位置目标。保留原厂电机 PD 不等于固定任务空间增益。

```mermaid
flowchart LR
  R["人类姿态与速度参考"] --> K["KinNet 可达投影与切空间速度"]
  U["本体描述、限位与九锚点"] --> K
  U --> J["在线 FK、Jacobian 与 Gramian"]
  O["本体状态反馈"] --> J
  J --> D["DynNet 锚点与关节间双向传输"]
  K --> D
  D --> I["任务力、阻抗与关节修正"]
  I --> A["导纳转换为关节位置目标"]
  A --> P["原厂 PD 位置伺服"]
  P --> O
```

## 评测与对比

| 证据 | 作者报告 | 口径 |
|---|---|---|
| 27 个未见本体仿真 | SEED-200 成功率 76.2%、LAFAN-60 30.4%；URMA 的对应值为 50.0%、10.7% | 总共 33 本体、16 品牌；6 个训练本体均不是 G1 |
| 未见本体仿真精度 | LAFAN MPJPE 73.0 mm，URMA 155.8 mm；严格 0.25 m 口径下 LAFAN 成功率 23.3% 对 1.9% | 位置误差依据人类锚点参考 |
| v2 真实 Unitree G1 | 29 DoF、机载闭环 50 Hz；走路、转向与舞蹈 10/10，无跌倒或吊架支撑 | 单台机器、橡胶垫；训练加入执行时延与摩擦随机化，未用 G1 数据训练且未调原厂 PD |

MuJoCo 训练用世界模型和 critic 不在部署推理链上。OpenLoong 的 12 分钟结果是仿真微调，不属于零样本或实机成效。

## 工程实践

接入新平台先核对锚点映射、关节顺序和符号、单位、增益、限位及可用力矩。用仿真核查误差、跌倒、饱和与高频抖振，再决定是否进入真机。作者的浏览器演示不是可复现策略包；未见训练、部署运行入口或 ONNX 下载，不画源码时序，未复跑仿真或实机。

### 源码运行时序图

**不适用**：已核对 arXiv:2612.05294 全文及参考来源，原文及公开主页均未提供可独立运行与核验的官方源码仓库入口。

## 局限

理想缩放同时保持几何、惯性及执行器能力的关系，不能推断任意近 90 kg 的实机可靠。力矩不足、活动范围偏小、摩擦或时延失配均可能破坏效果。分析中的耗散界有局部准静态假设，并非对全局稳定或安全的保证。

## 结论

共享的是策略权重，本体模型和锚点映射仍需逐机配好。判断跨本体效果前应拆开报告可达性、执行器饱和和闭环跟踪；不要把未见仿真机型的均值与单台真机试次合并。

## 关联页面

- [全身运动追踪](../methods/whole-body-motion-tracking.md)
- [人形行走任务](../tasks/humanoid-locomotion.md)
- [BFM 纵深](../../roadmap/depth-bfm.md)

## 参考来源

- [v2 论文归档与版本核对](../../sources/papers/zero-tracker_arxiv_2612_05294.md)

## 推荐继续阅读

- [作者主页及真实 G1 展示](https://zero-tracker.github.io/)
