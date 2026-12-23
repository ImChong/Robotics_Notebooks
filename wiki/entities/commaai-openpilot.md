---
type: entity
title: "openpilot：模块化驾驶辅助系统 / openpilot Modular Driver Assistance"
project_id: commaai-openpilot
project: https://github.com/commaai/openpilot
code: https://github.com/commaai/openpilot
tags: [entity, autonomous-driving, robotics, control, software, commaai]
status: complete
updated: 2026-12-23
summary: "comma.ai 开源驾驶辅助系统，利用模型感知、消息总线、控制器、车端接口与独立安全固件实现车道及纵向辅助控制。"
sources:
  - ../../sources/repos/commaai-openpilot.md
  - ../../sources/blogs/openpilot_1_0_model_card_release_2026-12-15.md
original:
  - ../../sources/repos/commaai-openpilot.md
  - ../../sources/blogs/openpilot_1_0_model_card_release_2026-12-15.md
related:
  - ../methods/pid-control.md
  - ../methods/model-predictive-control.md
  - ../concepts/can-bus-protocol.md
  - ../concepts/ipc-inter-process-communication.md
  - ./commaai-msgq.md
  - ./commaai-panda.md
  - ./commaai-opendbc.md
  - ./paper-sa-2504-19077-learning-to-drive-from-a-world-model.md
---

# openpilot：模块化驾驶辅助系统 / openpilot Modular Driver Assistance

**一手资料：** [1.0 官方公告](https://blog.comma.ai/openpilot1.0/) · [Model Card](https://blog.comma.ai/1.0release-model-card/) · [Release Notes](https://blog.comma.ai/1.0release/) · [v1.0 源码](https://github.com/commaai/openpilot/tree/v1.0) · [官方文档](https://docs.comma.ai/) · [世界模型论文](https://arxiv.org/abs/2504.19077) · [世界模型权重](https://huggingface.co/commaai/worldmodel-4B)

## 一句话定义

openpilot 是 comma.ai 面向受支持汽车的开源驾驶辅助系统，以独立进程组合感知、驾驶模型、状态判定、控制及车辆接口。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| ADAS | Advanced Driver Assistance Systems | 驾驶辅助，不等于无人驾驶 |
| CAN | Controller Area Network | 车辆控制器局域网 |
| IPC | Inter-Process Communication | 各进程交换传感和控制消息 |
| MPC | Model Predictive Control | 模型预测控制，纵向规划仍有独立候选 |
| DiT | Diffusion Transformer | 离线世界模型 |
| TD3 | Twin Delayed DDPG | 1.0 后训练采用其变体 |

## 为什么重要

可研究一个真实部署的多进程闭环：模型推理与控制指令分层，车型兼容性和安全控制交给独立模块，不依赖单个端到端程序。

## 核心原理

启动入口 launch_chffrplus.sh 建立 Python 环境、准备子模块后运行 manager.py；manager 根据设备状态启停受管理进程。cereal 使用 msgq 发布订阅传输消息，Cap’n Proto 定义序列化结构。controlsd 订阅 modelV2、车辆状态和控制相关消息，计算转向、加速度等 CarControl；card.py 经 opendbc 的车型接口将车辆 CAN 状态解析并生成可发送的控制报文。panda 的车端安全规则不由 Python 控制器绕过。

### 流程总览

以下图示基于官方 README 与所核对代码，区分模块职责，不表示所有模块在同一线程执行。

```mermaid
flowchart LR
  Cam["车载摄像头数据"] --> MD["modeld：驾驶模型"]
  MD --> Msg["cereal：Cap'n Proto + msgq"]
  Vehicle["车辆 CAN 反馈"] --> Panda["panda：CAN 接口与安全规则"]
  Panda --> Card["card：opendbc 车型解析"]
  Card --> Msg
  Msg --> Ctrl["controlsd：横纵向控制"]
  Ctrl --> Cmd["CarControl"]
  Cmd --> Card
  Card --> Panda
  Panda --> Vehicle
```

## 源码运行时序图

可执行入口与源码路径见[原始仓库归档](../../sources/repos/commaai-openpilot.md)；图示为源码核对的关键消息路径，非实车测试追踪。

```mermaid
sequenceDiagram
  autonumber
  participant Boot as launch_chffrplus.sh
  participant M as manager.py
  participant Model as modeld.py
  participant Planner as plannerd.py
  participant Ctrl as controlsd.py
  participant Card as card.py
  participant Board as pandad/panda
  Boot->>M: 启动 manager.py
  M->>M: ensure_running 管理进程
  Note over Model,Card: 各进程独立运行并经 cereal 发布订阅
  Model-->>Ctrl: modelV2（20 Hz）
  Model-->>Planner: modelV2
  Planner-->>Ctrl: longitudinalPlan（20 Hz）
  Board-->>Card: can 车辆帧
  Card-->>Ctrl: carState
  Ctrl-->>Card: carControl（100 Hz）
  Card->>Card: CI.apply 车型报文生成
  Card->>Board: sendcan 消息
  Board-->>Card: can 反馈
```

## 1.0 技术架构：模型统一横纵向，控制与安全仍分层

2026-12-15 comma.ai Autonomy Team 发布 1.0。场景速度规划（autospeed）退出实验模式；支持 openpilot 纵向控制的车型可由学习策略共同生成横向、纵向加速度目标。设定巡航速度仍是上限。前车预测与雷达融合、驾驶风格、驾驶员监控及独立 MCU 安全约束继续工作。**仍是 L2 驾驶辅助系统**，必须监督并随时接管，不承诺所有交通灯或障碍都能识别、安全停车。[官方发布说明](https://blog.comma.ai/1.0release/) · [安全限制](https://docs.comma.ai/limitations/)

### 输入、输出、模型规格

| 项目 | Springbok（外接 chestnut） | Scarab（端侧） |
|---|---|---|
| 视觉编码器 | ConvNeXt-XL，349M | FastViT-T12，7.1M |
| 每帧视觉 token | 32（4×8）×512 | 1×512（空间池化） |
| 预训练可训练参数 | 375M | 27.9M |
| RL 后训练可训练参数 | 12.5M | 6.4M |
| 共享离线模拟器 | 3.91B | 同左 |

每个宽/窄视角输入两张 512×256 YUV 图像。四层八头因果 Transformer 使用近两秒视觉历史；此外输入左右行驶制式、驾驶意图、横纵向延迟前视时间。v1.0 modeld 源码中 desire_pulse 8 项（上升沿触发），traffic_convention 2 项 one-hot，action_t 2 项（横/纵向前视时间）。双路 NV12 图像按标定变换，缓存和切片通过模型包元数据确定，不能把视觉 token 数当成完整输入维度。

| 输出 | 具体字段 |
|---|---|
| plan | 33 个非等间隔时间点覆盖 10 s；每点 15 项：0–2 位置、3–5 速度、6–8 加速度、9–11 欧拉姿态、12–14 角速度 |
| action | index 0 横向加速度、index 1 纵向加速度（m/s²）；运行时加工为曲率和加速度目标 |
| lead、lane lines、road edges | 预测前车状态与轨迹（0–10 s）、车道线和道路边界 |
| unvision | 双视角重建辅助训练，不是部署必需输出 |

### 训练与推理隔离

驾驶模型用约 200 万条一分钟片段监督预训练；轨迹标签来自视觉、GNSS、惯性融合，车道/前车标签使用分割及雷达。分割模型曾使用人工标注，不应宣称完全无需人工数据。共享 3.91B 视频 DiT 与双视角 VAE 使用约 1000 万片段训练。未来锚定的世界模型在离线模拟器读取已记录的未来画面、历史和模拟自车运动，预测下一视图与参考计划。部署驾驶策略只使用历史/当前输入，不需在线运行 4B 视频生成器。

RL 冻结视觉编码器；TD3 变体通过动作头更新时序策略。参考动作来自世界模型此前 0.6 秒的预测，以 max(0, 3 − 横纵向加速度绝对误差之和) 奖励，并惩罚 jerk 与曲率变化。Release Notes 分别列 Springbok 100k、Scarab 50k 后训练片段；Scarab 附加知识蒸馏，末轮利用 16k 缓存模拟窗口。

```mermaid
flowchart TD
    D["驾驶视频、定位和反馈"] --> L["自动标签：轨迹、车道、前车"]
    L --> P["监督预训练：视觉与时序策略"]
    D --> W["离线模拟器：双视角 VAE、DiT、参考计划"]
    P --> R["策略闭环采样"]
    R --> W
    W --> R
    W --> S["参考轨迹奖励"]
    S --> T["TD3 变体更新动作输出"]
    T --> R
    T --> E["Springbok 与蒸馏 Scarab"]
    E --> F["车载 modeld：20 Hz"]
    F --> G["规划、控制、车型接口、独立安全层"]
```

### 评测与指标

| 作者报告指标 | 0.11.2 | Scarab | Springbok |
|---|---:|---:|---:|
| 内部开环轨迹 MAE | 0.376 | 0.299 | 0.249 |
| 内部闭环全部片段通过率 | 63.43% | 64.42% | 64.59% |
| 内部闭环弯道通过率 | 58.82% | 53.85% | 50.98% |
| 内部高速速度收敛通过率 | 45.68% | 72.84% | 77.78% |
| AlpaSim（875 场景各一次）km/责任事件 | 3.62 | 8.24 | 13.81 |

内部策略闭环测试用深度重投影与 Gaussian splatting，与训练用学习模拟器分开；横向评测对平均复位数追加 3/26 m 每次的误差惩罚。Springbok 弯道通过率反而下降，平均复位从 0.431 降至 0.216。AlpaSim 同表 Alpamayo 2 Edge 12.99±0.63、Qwen-Drive 0.37，均非道路安全里程。PhysicalAI-AV 644 Gold clips 五秒 ADE：Springbok 1.665 m、Scarab 2.033、0.11.2 2.207；Alpamayo 0.772、Qwen-Drive 0.96 是 best-of-6，openpilot 单一计划且由视频估计当前车速，作者提醒不能直接横比。

## 工程实践

**v1.0 静态源码核对：** modeld 由图像帧驱动（标称 20 Hz），plannerd 由 modelV2 触发，纵向目标综合 E2E 模型、前车 MPC 与巡航候选；controlsd 订阅 selfdriveState，以标称 100 Hz 更新 carControl；card 由 CAN 接收驱动（期望 100 Hz），通过 opendbc 车型适配器输出报文。频率是源代码服务配置，不代表实际通信时延、每个 CAN ID 发送频率或执行器内部 PID 实测。

[独立训练示例 openpilot.distill/rl](https://github.com/YassineYousfi/openpilot.distill/tree/e53db05a0c78d2a75c9f3e66af988d2a0eca941e/rl) 以世界模型服务器 rollout，train.py 从参考 plan 生成目标动作做 MSE 拟合（DAgger-style），非生产 TD3 全套训练流水线。公开 4B 模型包混合精度，不根据文件尺寸推断显存或复现完整训练数据。本次未运行模型/车辆。


研究入口：先读 launch_chffrplus.sh → manager.py / process_config.py → cereal README → controlsd.py → card.py；车型支持与安装前提以官方 docs/CARS.md 为准。官方 README 给出设备安装入口 openpilot.comma.ai 及开发环境安装脚本。

## 局限与风险

官方定义是驾驶辅助，不是可放手无人驾驶系统；支持范围依车型、车型接口和硬件线束而变化。官方 README 标明软件用于研究、无保修并要求遵守当地法律；源码架构可读不代表已进行实车安全验证。

## 结论

**openpilot 是 comma.ai 可独立研究与复用的工程组件，不能把各层职责混为一个“自动驾驶算法”。**

- 按原仓库 README 的版本与依赖执行，不把文档示例当成实际车辆部署许可。
- 关注模型／控制、通信与车端报文、安全 MCU 各自的验证边界。
- 对具体硬件行为做 SIL/HIL 与场景检查；本页不宣称实车复现成功。

## 关联页面

- [Learning to Drive from a World Model（2025）](./paper-sa-2504-19077-learning-to-drive-from-a-world-model.md) — 方法前身
- [WAM 纵深路线](../../roadmap/depth-wam.md) — 学习型模拟器与上线策略边界

- [msgq](./commaai-msgq.md) — comma.ai 栈中的独立组件
- [panda](./commaai-panda.md) — comma.ai 栈中的独立组件
- [opendbc](./commaai-opendbc.md) — comma.ai 栈中的独立组件
- [CAN 总线协议](../concepts/can-bus-protocol.md)
- [进程间通信](../concepts/ipc-inter-process-communication.md)
- [车载通信架构](../concepts/robot-onboard-communication-architecture.md)
- [PID 控制](../methods/pid-control.md) — 对比控制回路与通讯层职责
- [模型预测控制](../methods/model-predictive-control.md) — 对比控制算法与车辆接口的分工
- [安全控制纵深路线 Stage 4](../../roadmap/depth-safe-control.md)

## 参考来源

- [官方仓库原文与源码核对归档](../../sources/repos/commaai-openpilot.md)
- [comma.ai/openpilot 官方 GitHub](https://github.com/commaai/openpilot)
- [固定 v1.0 提交](https://github.com/commaai/openpilot/commit/8773a6b3f7a92479638e2e97829a10d067f61e27)
- [1.0 Model Card 与版本说明归档](../../sources/blogs/openpilot_1_0_model_card_release_2026-12-15.md)

## 推荐继续阅读

- [官方文档／测试入口](https://docs.comma.ai/)
