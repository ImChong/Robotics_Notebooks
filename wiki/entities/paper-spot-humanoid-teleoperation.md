---
type: entity
tags: [paper, humanoid, teleoperation, vr, mit]
status: complete
original: ../../sources/papers/spot_humanoid_teleoperation_arxiv_2609_07933.md
updated: 2027-01-02
arxiv: "2609.07933"
project_id: spot-humanoid-teleoperation
project: https://owenowl.github.io/spot/
code: https://github.com/UMass-Embodied-AGI/SPOT-Unity
related:
  - ../tasks/teleoperation.md
  - ../tasks/loco-manipulation.md
  - ./paper-notebook-child-a-whole-body-humanoid-teleoperation-system.md
sources:
  - ../../sources/papers/spot_humanoid_teleoperation_arxiv_2609_07933.md
summary: "SPOT（arXiv:2609.07933）：binocular fisheye + wide FOV stereo display; visual stabilization; viewpoint-action decoupling; operator head turn doesn；官方公开 Unity VR 前端。"
authors:
  - "Lixing Fang"
  - "Ziyan Xiong"
  - "Sunli Chen"
  - "Zhiyang Dou"
  - "Chuang Gan"
---

# SPOT：面向空间感知的长时人形遥操作 / SPOT: Spatial Perception-Oriented Long-Horizon Humanoid Teleoperation

**SPOT**（*SPOT: Spatial Perception-Oriented Long-Horizon Humanoid Teleoperation*，[arXiv:2609.07933](https://arxiv.org/abs/2609.07933)）由 **马萨诸塞大学阿默斯特分校（UMass Amherst）；麻省理工（MIT）** 提出（公众号周更 ingest 见 [策展索引](../../sources/blogs/wechat_shenlan_weekly_humanoid_quadruped_2026-09-14.md)）。

> 署名核对（2027-01-02）：[arXiv:2609.07933v1 作者元数据](https://arxiv.org/abs/2609.07933v1)；论文标题与本节点或对应原文归档核对一致。机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

SPOT：面向空间感知的长时人形机器人遥操作 — binocular fisheye + wide FOV stereo display。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| FOV | Field of View | 视场角 |
| VR | Virtual Reality | 虚拟现实显示 |
| HRI | Human-Robot Interaction | 人机交互 |

## 为什么重要

传统第一人称遥操作把操作员头动直接映射机器人头，长时任务易晕且空间感知差。

## 核心信息

| 项 | 内容 |
|----|------|
| **机构** | 马萨诸塞大学阿默斯特分校（UMass Amherst）；麻省理工（MIT） |
| **开源** | 作者项目页已链接公开 SPOT-Unity；单独机器人控制依赖 Genesis-Humanoid |

## 核心原理

机器人端双目鱼眼采集；操作员端广 FOV 立体显示 + 视觉稳定；viewpoint-action decoupling 分离观察视点与执行动作。

### 流程总览

```mermaid
flowchart LR
  fish[双目鱼眼] --> stream[立体视频流]
  stream --> stab[视觉稳定]
  stab --> hmd[操作员 HMD]
  hmd --> decouple[视点-动作解耦]
  decouple --> robot[人形执行]
```

## 源码运行时序图

[SPOT-Unity 固定提交](https://github.com/UMass-Embodied-AGI/SPOT-Unity/tree/84e743956fdbe1c98abad162565fe6de906d2352)；只绘制此仓的前端和接收器，不表示 Unity 控制器直接发送关节控制指令。未运行。

```mermaid
sequenceDiagram
    participant P as VRStartupPanel
    participant V as OBSReceiver 与 DomeStabilizer
    participant I as XR 头显与手柄
    participant U as PoseUdpSender
    participant R as XRClient
    P->>V: 启动双目显示与可选相机 IMU 稳定
    P->>U: 启动姿态发送
    loop 前端更新
        V-->>V: 相机画面更新，按姿态稳像模式渲染
        I-->>U: 提供跟踪姿态及手柄状态
        U->>R: 序列化 UDP 姿态包
        R-->>R: 解析，变换坐标并保留最新帧
    end
```

## 工程实践

官方 Unity 前端使用 OpenXR 读取头显与控制器，左右并排鱼眼画面贴到虚拟穹顶；相机 IMU 用于显示稳定。姿态发送目标 120 Hz、相机请求 30 FPS，不是实际端到端频率，也不是机器人控制频率。机器人训练和部署另见 README 链接的 Genesis-Humanoid。

## 实验与评测

论文表 1：四项实机遥操作的平均任务时间为 19.69、7.43、9.76、11.54 s，成功率 98%–100%。开关任务的视点重新对齐为 0.39 s（普通第一视角 1.52 s）。附录 A.2 的 10 人问卷中 SPOT 视觉感知 3.4/5、舒适性 4.0/5；外视角舒适性 4.8/5，不能说 SPOT 对所有人最舒适。

## 结论

SPOT 通过视点-动作解耦与广 FOV 立体显示改善长时人形遥操作空间感知。

1. 双目鱼眼贴近机器人真实感知。
2. 视觉稳定减轻画面抖动。
3. 头动不直接驱动机器人头；不将有限主观舒适性评分视为晕动风险验证。
4. 适合长时 loco-manipulation。
5. 硬件管线是系统核心贡献。

## 与其他工作对比

| 对照 | 差异读法 |
|------|----------|
| 头动映射遥操作 | 易晕、头颈负载大 |
| 第三人称遥操作 | 空间深度感知弱 |

## 局限与风险

论文第 6 节明确把视频端到端时延视为瓶颈，未量化对大规模下游策略学习的影响；力、触觉和声音不在本视觉方案覆盖内。主观样本和任务配置有限。

## 关联页面

- [teleoperation](../tasks/teleoperation.md)
- [loco-manipulation](../tasks/loco-manipulation.md)
- [./paper-notebook-child-a-whole-body-humanoid-teleoperation-system.md](./paper-notebook-child-a-whole-body-humanoid-teleoperation-system.md)

## 参考来源

- [spot_humanoid_teleoperation_arxiv_2609_07933.md](../../sources/papers/spot_humanoid_teleoperation_arxiv_2609_07933.md)
- [公众号周更策展](../../sources/blogs/wechat_shenlan_weekly_humanoid_quadruped_2026-09-14.md)

## 推荐继续阅读

- [https://arxiv.org/abs/2609.07933](https://arxiv.org/abs/2609.07933)
