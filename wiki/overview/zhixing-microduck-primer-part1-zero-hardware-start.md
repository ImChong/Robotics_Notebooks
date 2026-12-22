---
type: overview
tags: [microduck, pollen-robotics, tutorial, wechat-curator, sim2real, open-source]
status: complete
updated: 2026-12-22
related:
  - ./zhixing-microduck-primer-album-technology-map.md
  - ./zhixing-microduck-primer-part2-play-without-code.md
  - ../entities/pollen-microduck.md
  - ../entities/pollen-microduck-rl.md
  - ../entities/open-duck-mini.md
original:
  - ../../sources/repos/microduck_rl.md
sources:
  - ../../sources/repos/microduck_rl.md
  - ../../sources/blogs/wechat_zhixing_microduck_primer_part1_zero_hardware_2026-10-02.md
  - ../../sources/raw/wechat_zhixing_microduck_primer_album_4688586645438726146.md
  - ../../sources/sites/pollen-robotics-microduck.md
summary: "智践行专辑第①篇：零硬件建立 Microduck 两仓分工（microduck_rl 训 / microduck 部署）与 61 维行走策略接口，为后续仿真玩与云训练铺路。"
---

# 具身智能入门① · 零硬件 Microduck 认知起点

## 一句话定义

**不买整机** 也能从 Pollen 开源栈入门：先分清 **Python 训练仓** 与 **Rust 机载 Runtime**，明确两边如何解释同一个 ONNX 策略的输入和输出。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 在 mjlab 仿真里学行走/技能 |
| ONNX | Open Neural Network Exchange | 导出给 Runtime 的策略格式 |
| MJCF | MuJoCo XML Format | 机器人仿真模型描述 |
| PPO | Proximal Policy Optimization | 默认训练算法 |
| BLE | Bluetooth Low Energy | 真机无网时 `duckctl` 通道 |

## 为什么重要

- 把 **商品机** 与 **开源软件** 拆开：学习 sim2real 不依赖预售到货。
- 与 [Open Duck Mini](../entities/open-duck-mini.md) 的 DIY 路线对照：Microduck 强调 **训练仓与机载程序共用策略接口**。

## 流程总览

以下按本页已归纳的机制与资料绘制，表示模块或阅读路径关系。

```mermaid
flowchart TD
    N0["microduck_rl 仿真训练"]
    N1["checkpoint"]
    N2["export.py 与归一化"]
    N3["ONNX 策略"]
    N4["61 维观测"]
    N5["机载策略推理"]
    N6["14 维动作与目标转换"]
    N7["50 Hz robotd"]
    N0 --> N1
    N1 --> N2
    N2 --> N3
    N3 --> N5
    N4 --> N5
    N5 --> N6
    N6 --> N7
    N7 --> N4
```

## 核心原理

### 两仓分工

| 组件 | 仓库 | 输出/输入 |
|------|------|-----------|
| 训练 | `pollen-robotics/microduck_rl` | checkpoint → **export.py** → ONNX |
| 部署 | `pollen-robotics/microduck` | 载入 ONNX，按 50 Hz 更新控制目标 |

### 先核对行走策略的输入与输出

- **61 维观测** = 48 维状态与动作历史（两个三轴量、14 个位置、14 个速度、14 个上一时刻动作）+ 13 维命令（速度 3、头部 4、身体姿态 6）；未用槽位 **零填充**。
- **14 维动作** = 关节偏移量，仿真器按比例缩放后加到默认姿态上；与 [Microduck RL](../entities/pollen-microduck-rl.md) 关节表一致。

## 工程实践

1. 读 [产品页](https://pollen-robotics.com/microduck) 与 [Runtime README](https://github.com/pollen-robotics/microduck) 建立能力清单（走、滚、起身…）。
2. 浏览 [microduck_rl 任务表](https://github.com/pollen-robotics/microduck_rl#tasks) 看主任务 `Mjlab-Velocity-Flat-MicroDuck`。
3. 下一篇直接在仿真 **玩** 官方策略，无需写代码。

## 局限与风险

- 本例由策略外部控制鸭嘴，所以 15 路硬件舵机中只给 14 路输出动作：口径差见 [pollen-microduck](../entities/pollen-microduck.md) 实体页，勿混读为 bug。
- 若模型也控制鸭嘴，需要重新核对模型的输入、输出维度和关节顺序。

## 关联页面

- [专辑技术地图](./zhixing-microduck-primer-album-technology-map.md)
- [② 不写代码先玩](./zhixing-microduck-primer-part2-play-without-code.md)

## 参考来源

以下以官方版本 `29fe1f1a` 为准，专辑用于定位主题。本页为静态核对，未运行训练或真机。见[Microduck 训练与机载仓、导出及推理源码核对记录](../../sources/repos/microduck_rl.md)

- [wechat_zhixing_microduck_primer_part1_zero_hardware_2026-10-02.md](../../sources/blogs/wechat_zhixing_microduck_primer_part1_zero_hardware_2026-10-02.md)

## 推荐继续阅读

- [Pollen Microduck 实体页](../entities/pollen-microduck.md)
