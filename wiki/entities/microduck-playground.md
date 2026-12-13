---
type: entity
project_id: microduck-playground
project: https://microduckplayground.com
code: https://github.com/Vottivott/microduck-playground
status: complete
updated: 2026-12-13
tags: [locomotion, simulation]
original:
  - ../../sources/repos/vottivott-microduck-playground.md
sources:
  - ../../sources/repos/vottivott-microduck-playground.md
related:
  - ../methods/robot-simulation-integration.md
  - ../tasks/humanoid-locomotion.md
summary: "面向 Pollen Microduck 的社区实验仓，整理 MuJoCo/mjlab 的双足强化学习实验、策略、评测和 3D 打印配件。"
---

# Microduck Playground：桌面双足机器人仿真、策略和硬件配件 | Microduck Playground

Vottivott（社区维护者）。2026 年 9 月建库，本次核对 2026 年 12 月的公开快照。

## 一句话定义

面向 Pollen Microduck 的社区实验仓，整理 MuJoCo/mjlab 的双足强化学习实验、策略、评测和 3D 打印配件。

## 英文缩写速查

| 缩写 | 英文全称 | 本文含义 |
|---|---|---|
| RL | Reinforcement Learning | 用于双足技能学习的强化学习 |

## 为什么重要

小平台让实验者能检查步态、坐起与进出充电座的控制链，也容易把仿真成功错当成硬件可复现。

## 核心机制

以独立实验目录保存任务配置与训练产物，将机器人仿真、策略评估及硬件生成器分开。MicroDock v3 用机械导向和随动连接件辅助进座。

```mermaid
flowchart LR
    A["实验配置与机体资产"] --> B
    B["训练或加载策略"] --> C
    C["按场景执行仿真评测"] --> D
    D["回看轨迹与误差"]
```

## 实验与评测

固定提交的 MicroDock v3 随机试验中，普通与较硬两种线缆条件各 90 次；进座、脱离均各为 90/90，站立分别 90/90 和 89/90。全是仿真；北京时间 12 月 10 日提交是渲染依赖兼容修复，非首次发布。

## 与对照方法比较

适合对照打印装配、仿真对接、真机电气与姿态公差这几层；发布步态策略不意味着已验证自主充电。

## 工程实践与局限

仿真未完整建模 PLA 弯曲、实物接头浮动与整段线缆；真机充电座仍在验证。代码 Apache-2.0、硬件 CC BY-NC-SA 4.0。

## 源码运行时序图

静态核对 MicroDock v3 仿真和回放入口；代码 Apache-2.0，硬件文件另用 CC BY-NC-SA 4.0。未运行。

```mermaid
sequenceDiagram
    participant C as swing_trials.py
    participant D as FlexDock 仿真
    participant P as 既有控制策略
    participant O as 计数和回放
    C->>D: 读取充电座设计和试验种子
    D->>P: 依次请求进座、退出、站立与走离动作
    P-->>D: 返回各阶段控制动作
    D-->>C: 返回对接和释放事件
    C->>O: 写 JSON 统计或可选 50 Hz 位姿回放
```

## 结论

适合作为小型双足仿真与实验复现入口。充电座的仿真通过率之外，还需独立验证机械装配、公差和电气接触。

## 关联页面

- [Robot Simulation Integration · 机器人仿真环境集成](../methods/robot-simulation-integration.md)
- [Humanoid Locomotion (人形机器人移动)](../tasks/humanoid-locomotion.md)

## 参考来源

- [原文核对归档](../../sources/repos/vottivott-microduck-playground.md) · [官方仓库](https://github.com/Vottivott/microduck-playground) · [固定版本](https://github.com/Vottivott/microduck-playground/tree/93a94d4c6af5b7318578a28552024bd631771708) · [作者资料](https://microduckplayground.com) · [站点文档](https://microduckplayground.com) · [固定源码快照](https://github.com/Vottivott/microduck-playground/tree/93a94d4c6af5b7318578a28552024bd631771708)

## 推荐继续阅读

先对照README 的版本表、MicroDock v3 文档与评测入口，再检验本地输入、控制接口及测量口径是否与原文一致。
