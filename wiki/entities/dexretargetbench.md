---
type: entity
project_id: dexretargetbench
code: https://github.com/DexRetargetBench/h2r-bench
project: https://dexretargetbench.github.io/
status: complete
updated: 2026-12-08
summary: "固定人手示范、目标机器人和仿真条件，检验控制器能否闭环复现示范物体的运动，而不只比较手部姿态。"
related:
  - ../methods/robot-motion-retargeting-workflow.md
  - ../methods/embodied-agent-benchmarking.md
  - ../tasks/manipulation.md
sources:
  - ../../sources/repos/dexretargetbench.md
original:
  - ../../sources/repos/dexretargetbench.md
---

# DexRetargetBench：灵巧手物交互重定向评测｜Benchmarking Dexterous Human-to-Robot Retargeting

## 一句话定义

固定人手示范、目标机器人和仿真条件，检验控制器能否闭环复现示范物体的运动，而不只比较手部姿态。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| H2R | Human-to-Robot | 从人类示范迁移到机器人 |
| SR | Success Rate | 完整有效回合满足物体重现阈值的比例 |

## 为什么重要

手的姿态看起来对，并不保证接触后的物体运动也对；统一物理闭环能测出这个差异。

## 核心机制

官方 sim 赛道中，MuJoCo 服务端独占物理和回合状态。控制器通过 Unix socket 发送关节目标（按配置可附腕部目标），不能重置、终止、施加外力或直接设置状态。评测脚本比较物体表面点距离、部件姿态和关节角，再按案例等权汇总。

## 流程总览

```mermaid
flowchart LR
  A[固定人手示范和机器人] --> B[生成并校验套件]
  B --> C[物理服务端运行闭环]
  C --> D[记录物体轨迹]
  D --> E[成功率和各项误差]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  participant C as hold_pose.py
  participant S as MuJoCo 服务端
  participant M as metrics.py / aggregate.py
  C->>S: 连接 Unix socket
  S-->>C: hello 返回任务、机器人、回合和时间步
  C->>S: start 绑定 ID 并声明输入
  loop 回合未结束
    S-->>C: 当前帧
    C->>S: step 含 tick 和关节目标
  end
  S-->>C: done
  S->>M: 用服务端记录的轨迹计算指标
```

## 评测与对比

v0.4 共 50 项，ARCTIC、OakInk2、HOT3D、TACO、DexterHand 各 10 项。该版本统一默认接触摩擦，替换 ARCTIC 华夫饼机案例，并调大手机铰链阻力。官方 SR 要求每帧物体平均表面点距离不超过 5 cm，各部件朝向与铰链角误差不超过 30°；崩溃和超时计失败。

## 工程实践

先用 check-suite 校验 ID；提交时一起记录 suite、赛道、种子和超时数。hold_pose 只检查连接握手，不能证明研究结果。

## 局限与风险

同题允许训练与调参，不是零样本泛化或真机评测。method-sim 不等于官方 MuJoCo sim 赛道；跨版本不应直接对比。代码 Apache-2.0；复建 v0.4 需额外取得 ARCTIC 和 HOT3D，数据授权以各上游为准。未核实独立官方论文，不运行完整仿真。

## 结论

横比方法时应固定套件版本、目标机器人、仿真器和赛道。

## 关联页面

- [机器人动作重定向工作流](../methods/robot-motion-retargeting-workflow.md)
- [具身智能体评测](../methods/embodied-agent-benchmarking.md)
- [机器人操作](../tasks/manipulation.md)

## 参考来源

- [一手资料与核对记录](../../sources/repos/dexretargetbench.md)
- [官方主页](https://dexretargetbench.github.io/) · [v0.4 固定源码](https://github.com/DexRetargetBench/h2r-bench/tree/68d7f7687cba3c991c87719b8cd7aae156b4f362) · [评测指标](https://github.com/DexRetargetBench/h2r-bench/blob/68d7f7687cba3c991c87719b8cd7aae156b4f362/docs/evaluation/metrics.md)

## 推荐继续阅读

见 [v0.4 复建文档](https://github.com/DexRetargetBench/h2r-bench/blob/68d7f7687cba3c991c87719b8cd7aae156b4f362/docs/suites/v0.4.md)。
