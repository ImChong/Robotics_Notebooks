---
type: entity
project_id: mozi-desktop-biped-zhibanpanda
official_repo: https://github.com/ZhibanpandaRobot/mozi_rl
code: https://github.com/ZhibanpandaRobot/mozi_rl
tags: [humanoid, locomotion, sim2real, mujoco, reinforcement-learning, motion-tracking]
status: complete
updated: 2026-12-03
summary: "MOZI 墨子是 19 个可控舵机关节的桌面双足机器人；mozi_rl 公开模型、强化学习、动作模仿与 MuJoCo 回放，真机 runtime 与权重未能在公开树验证。"
original:
  - ../../sources/repos/zhibanpandarobot-mozi-rl.md
sources:
  - ../../sources/repos/zhibanpandarobot-mozi-rl.md
related:
  - ../tasks/humanoid-locomotion.md
  - ../methods/whole-body-motion-tracking.md
  - ../methods/sim2real-transfer-workflow.md
  - ./paper-supermimic.md
---

# MOZI Desktop Biped Robot｜MOZI 墨子桌面双足机器人

## 一句话定义

MOZI 是采用 Linux 与 MCU 分层架构的桌面级双足机器人；其公开的 `mozi_rl` 面向 19 关节模型、行走强化学习、动作模仿和仿真回放，不包含完整的实机运行环境。

## 英文缩写速查

| 缩写 | 英文全称 | 在本项目中的用途 |
|---|---|---|
| RL / IL | Reinforcement Learning / Imitation Learning | 行走策略和运动模仿 |
| PPO | Proximal Policy Optimization | 行走训练的策略优化算法 |
| DAgger | Dataset Aggregation | 用教师标注学生访问的状态，训练起身与步态交接 |
| BAM | Better Actuator Models | 描述舵机动力学的仿真库 |
| URDF / MJCF | Unified Robot Description Format / MuJoCo XML Format | 机器人模型与仿真场景 |
| ONNX | Open Neural Network Exchange | 导出的策略文件格式 |

## 为什么重要

它给[人形机器人行走](../tasks/humanoid-locomotion.md)提供一个小尺度工程案例：同一本体可以给不同技能配不同策略，但关节顺序、时间步、零位和增益必须一同核对。能在 MuJoCo 加载模型，不等于生成的策略已经满足[仿真到实机](../methods/sim2real-transfer-workflow.md)的接口和安全要求。

## 核心机制

| 路径 | 已核实的接口 | 发布边界 |
|---|---|---|
| SuperMimic 模仿 | V1.0，19 个动作维度；零位为 0 rad，4 ms 物理步、5 个子步对应 20 ms 策略周期；STS3215 BAM；导出 ONNX 与 JSON | 有样例动作和参考轨迹，运行权重未在固定版本公开树找到 |
| 行走 | `moziv2` 策略配方，63 维观测、18 维动作，不以策略输出驱动头部；PPO | 有训练与 MuJoCo 回放入口，不能混用 V1.0 模仿策略 |
| 起身与行走交接 | `moziv2`，用在线 DAgger 从行走、起身、站立教师学习；文档说明起身阶段需屏蔽速度指令 | 文档提及的教师、初始权重、姿态池未随已核实提交出现；未验证实机部署 |
| 跑步 | 文档指向外部权重，没有独立训练配方 | 不把可评估等同于可从零训练 |

对[全身动作跟踪](../methods/whole-body-motion-tracking.md)，MOZI 适配了 [SuperMimic](./paper-supermimic.md)。重定向将外部动作变为该本体的参考轨迹，训练后将策略导出给离线回放。SuperMimic 的 Policy A-order 与 MJCF 的 Tree C-order 不同，固件还有舵机编号顺序；例如右髋 yaw 在 A 序为第 4 号、C 序为第 6 号（从 0 起算），不应按数组位置直接透传。

```mermaid
flowchart LR
  A["URDF / MJCF + 网格"] --> B["核对模型与舵机参数"]
  R["参考动作"] --> C["重定向到 MOZI"]
  C --> D["SuperMimic 训练"]
  B --> D
  B --> E["行走 PPO 或起身 DAgger"]
  D --> F["按配方导出策略"]
  E --> F
  F --> G["MuJoCo 回放与协议检查"]
  G -. "上机需另有可审查的 runtime" .-> H["真机运行"]
```

## 工程实践

建议先从官方 CPU 路径检查模型和合同，再决定是否投入 GPU 做训练。检查项至少包含关节名称、观测和动作形状、正负方向、零位、周期、发布文件是否齐全。源代码的兼容层不应被视为安全证明。

在固定版本上用 MuJoCo 3.8.1 实跑官方 CPU 预检与两组测试：模型报告 19 关节、19 动作维度与 0.02 s 策略周期；12 个测试及 2 个子测试通过。仅验证模型/接口，未训练、未运行 ONNX 策略，也未接触真机。

## 源码运行时序图

以下为 SuperMimic 离线回放路径（源自公开回放脚本，不代表 MCU 控制实际时延，也不等价于运行实机程序）：

```mermaid
sequenceDiagram
  participant M as "MuJoCo 状态与参考轨迹"
  participant S as "tools/sim2sim.py"
  participant O as "ONNX 策略"
  participant A as "BAM 执行器模型"
  loop 每个 20 ms 策略步
    M->>S: 读取本体状态与参考窗口
    S->>O: 拼接观测并检查维度后推理
    O-->>S: 返回 A 序动作
    S->>S: 换算目标角度、限制范围、按关节名转 C 序
    loop 5 个 4 ms 子步
      S->>A: 延迟队列提供目标
      A->>M: 更新执行器，下一个仿真子步
    end
    M-->>S: 更新观测历史和回放指标
  end
```

时序来自公开回放脚本，不代表 MCU 控制实际时延，也不等价于运行实机程序。

## 局限与发布状态

- 官方动图是侧向行走、倒地起身、舞蹈和跳跃的定性展示；未见可复测的统一真机成功率。
- `mozi_runtime` 的公开仓库核对时为空，训练仓不含可审查的实机执行、Web 工作台、STM32 固件或发布入口，也未验证完整硬件 BOM 和制造文件。
- MIT 只覆盖项目原创代码与文档；上游代码、演示媒体、动作和训练产物需看各自条款，不按仓库许可统一推定。

## 关联页面

- [人形机器人行走](../tasks/humanoid-locomotion.md)
- [全身动作跟踪](../methods/whole-body-motion-tracking.md)
- [仿真到实机实践](../methods/sim2real-transfer-workflow.md)
- [SuperMimic 论文](./paper-supermimic.md)

## 参考来源

- [官方代码与发布边界归档](../../sources/repos/zhibanpandarobot-mozi-rl.md)

## 推荐继续阅读

- [MOZI 官方工具文档](https://github.com/ZhibanpandaRobot/mozi_rl/blob/493ccd1e3130c7da29f6e10c5738bde8483fb77b/docs/en/tools.md)
- [MOZI V1.0 模型与策略契约](https://github.com/ZhibanpandaRobot/mozi_rl/blob/493ccd1e3130c7da29f6e10c5738bde8483fb77b/model/README.md)
