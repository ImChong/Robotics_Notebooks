---
type: entity
project_id: unitree-dex5s-vision-teleop
code: https://github.com/unitreerobotics/unitree_dex5s_vision_teleop
repository_owner: unitreerobotics
tags: [repo, unitree, dexterous-hand, manipulation, reinforcement-learning, teleoperation]
status: complete
updated: 2026-12-28
summary: "通过单目 RGB 相机的 21 个手部关键点，经自适应指尖重定向到 22 维 Dex5-S 关节目标；支持仿真和真机 DDS 客户端，硬件桥与逐台标定文件未开放。"
original:
  - ../../sources/repos/unitree-dex5s-vision-teleop.md
sources:
  - ../../sources/repos/unitree-dex5s-vision-teleop.md
related:
  - ./unitree-dexterous-hand-services.md
  - ./unitree-sdk2.md
  - ../methods/robot-motion-retargeting-workflow.md
  - ../tasks/teleoperation.md
---

# Unitree Dex5-S Vision Teleop：单目视觉遥操作

## 一句话定义

通过单目 RGB 相机的 21 个手部关键点，经自适应指尖重定向到 22 维 Dex5-S 关节目标；支持仿真和真机 DDS 客户端，硬件桥与逐台标定文件未开放。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| DoF | Degrees of Freedom | 灵巧手自由度 |
| RL | Reinforcement Learning | 强化学习 |
| IK | Inverse Kinematics | 从关键点约束到关节位置 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 机构 | 宇树科技（Unitree Robotics） |
| 版本与许可 | Linux x86_64 / Python3.10，USB RGB 相机；HaMeR GPU、MediaPipe CPU；BSD-3-Clause，MANO 与第三方独立许可。 |
| 代码 | [固定提交](https://github.com/unitreerobotics/unitree_dex5s_vision_teleop/tree/0f03004a27989426322119fad9180624e1605288) |

## 为什么重要

面向灵巧手实际研发，运动参考或视觉关键点和目标关节之间，需要区分几何重定向、控制优化及物理回放验证。

## 核心机制与流程

单 RGB 相机→MediaPipe 21×3 landmarks，或 MediaPipe 2D box+HaMeR 3D 关键点（可选 TensorRT FP16 输入 B×3×256×256、输出 B×21×3 与 B×3 相机参数）→手侧映射/尺度校准与 pinch 权重→SLSQP 限位 IK，分析 Jacobian、Huber 指尖/相对距离、方向、姿态与前帧平滑项→低通后的 22 维 qpos。五个姿势互动标定（张手、拇指分别捏合四指）约30s。Web 控制台独立于 DDS 发送，默认 50Hz 命令、2s startup ramp；相机采样及推理频率不同，源码默认相机640×480、文档建议720p30Hz+。

```mermaid
flowchart LR
  N0["单目 RGB"] --> N1["MediaPipe / HaMeR 21点"]
  N1["MediaPipe / HaMeR 21点"] --> N2["LandmarkMapper 标定"]
  N2["LandmarkMapper 标定"] --> N3["PoseSolver 限位 IK"]
  N3["PoseSolver 限位 IK"] --> N4["滤波 qpos22 / Web 或 DDS"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant V as vision_runner
  participant M as LandmarkMapper
  participant S as PoseSolver
  participant H as ShowcaseHardware
  V->>M: 21点 hand landmarks
  M->>S: 手侧变换与目标
  S-->>V: 22关节 qpos
  V->>H: 最新滤波目标
  H->>H: 独立 watchdog 检查
  H-->>V: 状态反馈
```

## 工程实践

CPU backend 可优先用 --no-hardware 测试相机/重定向，HaMeR 需要另取上游 checkpoint 与 MANO。真实控制需单独 SDK dex5_lonicera 闭源桥、逐台校准与安全验收；Connect→Start 是明确启动门槛。

## 验证与评测

源码 guard：状态年龄≤0.5s，输入与跟踪目标0.6s，页面心跳1.5s；有效图像但手丢失暂时保持实测姿态，连续30s停止；无效输入停止，不同于单纯丢手。Pause view 仅冻结展示而非停止硬件。核对本地模拟 driver 的 tracking 与 hold 两个断言，35 个选取 Python 文件 AST 解析通过，不代表真实闭环延迟和精度。无公开重复成功率/误差 benchmark。

## 局限与风险

不将 22 关节输出视为人手精确复现保证。遮挡、光照、单目深度模糊、左右手及相机切换均需验收，显示暂停不等于停机；真实设备接口和安全必须现场确认。

## 关联页面

- [unitree-dexterous-hand-services](./unitree-dexterous-hand-services.md)
- [unitree-sdk2](./unitree-sdk2.md)
- [robot-motion-retargeting-workflow](../methods/robot-motion-retargeting-workflow.md)
- [teleoperation](../tasks/teleoperation.md)

- [运动重定向纵深路线](../../roadmap/depth-motion-retargeting.md)

## 参考来源

- [官方源码和评测归档](../../sources/repos/unitree-dex5s-vision-teleop.md)
- [官方 README](https://github.com/unitreerobotics/unitree_dex5s_vision_teleop/blob/0f03004a27989426322119fad9180624e1605288/README.md)

## 推荐继续阅读

- [部署前 Sim2Real 验证](../concepts/sim2real.md)
