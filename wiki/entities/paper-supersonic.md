---
type: entity
project_id: paper-supersonic
project: https://nvlabs.github.io/SuperSONIC/
venue: "NVIDIA GEAR 技术报告（v0，2026-12-18）"
status: complete
updated: 2026-12-20
tags: [humanoid, loco-manipulation, whole-body-control, perceptive-locomotion, motion-token]
summary: "NVIDIA SuperSONIC 将视觉导航、越障和拾放接入同一全身运动接口：上层预测运动与意图潜码，G1 的低层控制器结合本体反馈解码为关节目标。"
original: ../../sources/papers/paper-supersonic.md
sources:
  - ../../sources/papers/paper-supersonic.md
related:
  - ../methods/whole-body-motion-tracking.md
  - ../methods/pie-perceptive-locomotion.md
  - ./nvidia-sonic.md
---

# SuperSONIC：统一人形机器人感知与移动操作 / SuperSONIC: Scaling and Unifying Perceptive Skills for Humanoid Loco-manipulation

## 一句话定义

用同一套全身运动潜码表达走路、跨楼梯和抓物，让上层专心看场景、选动作，底层专心追踪、保持平衡并控制关节。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| WBC | Whole-Body Controller | 用本体反馈把上层潜码解成全身关节目标 |
| FSQ | Finite Scalar Quantization | 将每个潜码坐标量化到有限等级 |
| EEF | End Effector | 末端执行器；训练时可提供腕部参考轨迹 |
| DDS | Data Distribution Service | G1 硬件进程的通信方式 |

## 为什么重要

同一个任务里，机器人可能先上楼，再从地上拾物。若每种行为有自己的输入输出和控制器，衔接时就得切换控制接口。SuperSONIC 把接口统一在运动潜码上；语义规划依然是独立层，并不要求低层直接理解任务语言。

## 方法与核心原理

**System 0：全身控制。** 以强化学习训练多任务追踪器。输入是 64 维运动码、32 维意图码，以及 10 步 × 93 维本体反馈。运动码表示身体参考运动；意图编码器可读末端或全局连杆参考轨迹，部署时感知策略直接提供潜码。控制器自身不读摄像头，解码后发 29 个 G1 身体关节目标；两侧夹爪走独立命令通道。

**System 1：感知动作。** 相机历史、关节/夹爪反馈及提示构成条件。流匹配配置的状态为 3 步 × 46 维，动作每步 98 维 = 64 运动 + 32 意图 + 2 目标夹爪宽度。分组自回归版不能按连续 98 维接口理解：身体坐标为离散等级，夹爪每 20 帧以独立开合事件表达；四组生成 80 步，对应 50 Hz 播放的 1.6 秒。它不是 GR00T N1.7 那条「64 维身体码 + 左右手各 7 维」接口。

**System 2：任务编排。** 上层可通过 API 或界面选择导航、拾取等技能。API 的楼宇任务还使用预建的手机 LiDAR 地图及定位；不能把某个感知技能不读显式深度图，解释为整条系统不使用 LiDAR。

**数据怎样扩大。** 报告将真实遥操作、合成导航、地形和拾取数据放进共同接口。合成部分约 334.8 万个被接受的视觉回合、8,827.9 小时，其中拾取的 185,504 条不同轨迹被多次渲染为约 153 万回合，不是 153 万次真机示范。为旧控制器记录进行重编码时，固定源和目标 WBC，匹配相同状态下的关节扭矩及受扰后的扭矩响应，而不只是换一个编码器重算。

```mermaid
flowchart TD
  A["真机遥操作、动作参考、仿真合成"] --> B["统一运动与意图潜码"]
  B --> C["训练感知策略"]
  D["图像历史、本体反馈和任务提示"] --> C
  C --> E["动作块：身体潜码及夹爪目标"]
  E --> F["System 0 结合当前本体反馈解码"]
  F --> G["29 个身体关节目标"]
  E --> H["独立夹爪命令"]
  G --> D
```

## 评测与对比

| 真机任务 | 作者报告 | 口径 |
|---|---:|---|
| 桌面、地面、变化平台拾取；放置 | 94/100、78/100、87/100；88/100 | 每类各 100 次，允许最多两次自主重试 |
| 室内楼梯；开放场景楼梯 | 99/100；171/176 | 按完整一段楼梯计，不是逐台阶；不允许重试 |
| 目标导航 | 178/184 | 两个训练未见房间；在目标 1.7 m 内停下，无大碰撞或超过 5 秒的停顿；成功允许小碰触 |

另一个 30 物体的重编码试验中，直接重编码为 63.3%，匹配扭矩和反馈后在两个目标 WBC 上分别为 86.7% 和 96.7%，源 WBC 为 86.7%。这不是上表 100 次真机拾取的消融。

## 结论

**SuperSONIC 通过统一运动与意图潜码，让多个感知技能复用同一套全身控制接口。**

1. 更换控制器时，按报告的实验同时检查参考关节扭矩和受扰后的反馈响应，并抽查重编码后的拾取效果。
2. 评测拾放、楼梯和导航时逐项写明成功判据及重试次数。表 7–11 的试验协议对应不同能力，汇报时应保留各自分母。
3. 集成时区分策略请求、潜码解码和硬件重发的频率，按动作时间戳检查异步推理完成后仍有效的步数。

## 工程实践

附录 F 区分了四个时钟：相机 **30 Hz**；示例异步策略请求在操作/导航 **1 Hz**、地形/摇杆 **2.5 Hz**；动作块逐步送给 WBC **50 Hz**；硬件进程 **500 Hz** 用 DDS 重发最新关节目标。500 Hz 不是重新推理。新块到达时跳过推理期间已经过去的步数。先对齐采样时间戳、动作序号、夹爪毫米单位和训练/部署编码器版本，再比较闭环时延。

以下时序依据报告附录 F 的部署接口。

```mermaid
sequenceDiagram
  participant Cam as 相机服务
  participant Client as 策略客户端
  participant S1 as 感知推理
  participant S0 as 全身控制器
  participant G1 as G1 与夹爪
  Cam->>Client: 30 Hz 图像和时间戳
  Client->>S1: 异步请求动作块
  S1-->>Client: 运动和意图潜码、夹爪目标
  Client->>S0: 50 Hz 送当前有效步
  S0->>G1: 29 关节目标；DDS 重发最新值
  S0->>G1: 独立夹爪通道
  G1-->>S0: 本体反馈
  S0-->>Client: 状态反馈
```

## 源码运行时序图

**不适用**。截至 2026-12-20，官方项目页的代码入口标注为「Code Coming soon」。[SuperSONIC 项目页](https://nvlabs.github.io/SuperSONIC/)

## 局限

BONES-SEED 动作追踪评测中 98.5% 的记录与训练记录重叠；训练参考上的全身控制评测也不等于未见场景。附录 H 的拾放仿真为隔离参考追踪关闭了机器人与桌面的碰撞，不能用来证明现场避免碰撞。报告中的楼宇长程演示不是大样本成功率。

## 关联页面

- [全身运动追踪](../methods/whole-body-motion-tracking.md)：从单纯跟踪扩展为可供上层多个感知技能共用的接口。
- [感知步行](../methods/pie-perceptive-locomotion.md)：本方法把相机感知置于上层，低层只用本体反馈和潜码。
- [NVIDIA SONIC](./nvidia-sonic.md)：同为运动潜码控制，SuperSONIC 增加独立意图通道和多任务感知学习。

## 参考来源

- [NVIDIA 技术报告通读记录](../../sources/papers/paper-supersonic.md)

## 推荐继续阅读

- 阅读 §2–5、表 7–11 和附录 D、F、H，核对模型接口、试验协议与部署时序。[NVIDIA 技术报告 v0](https://nvlabs.github.io/SuperSONIC/SuperSONIC_v0.pdf)
