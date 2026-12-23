---
type: entity
project_id: async-rua
arxiv: "2612.35234"
project: https://suhzhang.github.io/AsyncRUA/
code: https://github.com/SuhZhang/AsyncRUA
status: complete
updated: 2026-12-23
tags: [paper, robotics, robot-use-agent, asynchronous, nus]
summary: "冻结 VLM 的单条末端指令接口仍可通过预测、流式校正与轨迹衔接减小机器人空闲；基于仿真逻辑时间评估。"
original:
  - ../../sources/papers/asyncrua-arxiv-2612-35234.md
sources:
  - ../../sources/papers/asyncrua-arxiv-2612-35234.md
  - ../../sources/sites/asyncrua-project.md
  - ../../sources/repos/asyncrua.md
related:
  - ../concepts/robot-use-agent.md
  - ../methods/robot-agent-harness.md
  - ../tasks/manipulation.md
  - ./spar-robot-use-agent.md
  - ./paper-datum.md
---

# AsyncRUA：让机器人边执行边预测下一条指令 / Keep Moving, Robot

[论文](https://arxiv.org/abs/2612.35234) · [项目页](https://suhzhang.github.io/AsyncRUA/) · [代码](https://github.com/SuhZhang/AsyncRUA)

## 一句话定义

不改 VLM 权重与单条末端动作协议，用预计终点提前生成下一条指令，再根据真实反馈校正执行。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| RUA | Robot-Use Agent | 机器人使用智能体 |
| VLM | Vision-Language Model | 图像与语言模型 |
| EEF | End Effector | 末端执行器 |

## 为什么重要

调用时间缩短不等于机械臂连续运动。即使推理瞬时完成，逐个 waypoint 停稳仍拖慢任务；预测与控制器的双层调度同时解决这两个瓶颈。

## 核心信息

| 项目 | 内容 |
|---|---|
| 机构 | 新加坡国立大学（National University of Singapore）xML Lab |
| 作者 | Shihua Zhang、Zhenxiong Tan、Shizun Wang、Qiuhong Shen、Xinchao Wang |
| 版本 | arXiv:2612.35234v1（2026-12-21） |
| 代码 | MIT |
| 基座 | 冻结 SPAR-9B-RL-LIBERO-Fast |
| 评测 | MuJoCo / robosuite，20 Hz 控制，H100 |

## 核心原理

每轮输入固定相机与腕部相机图像、实测末端位姿和夹爪宽度、指令与历史。输出 JSON arm 的 x/y/z（cm），roll/pitch/yaw（rad）与 gripper width 符号；是相对动作请求，不是关节角或力矩。先执行当前动作，把预计目标状态和上一帧图像送同一模型预测下一条指令；预测不进入观察—更新历史。

真实观察到达后，校正通过 draft 的精确 greedy token 验证加速，重对齐后可再次提出 token。字段完整才判断容差：平移 1 cm，角度 0.05 rad，夹爪符号变化均触发制动信号；同控制边界已收到完整更新则直接应用。预测/制动过程中夹爪不变，更新后才执行夹爪命令。交接目标基于采样时测得状态而非当前临时位姿，避免重复位移。

Motion Blending 对方向接近、夹爪无变化、姿态相容且有制动距离的动作提前切换目标，重新观测后保持同一预期物理终点。20 Hz 控制器每 50 ms 判断一次，不能理解为 VLM 输出 20 Hz。

### 流程总览

```mermaid
flowchart LR
    A["双相机、状态、历史、指令"] --> B["VLM 更新指令"]
    B --> C["实际动作与预计终点"]
    C --> D["同一 VLM 提前预测"]
    D --> E["下一观察到达：校正"]
    D --> F["相容时提前衔接"]
    E --> G["字段偏差检查与制动"]
    G --> H["更新交接，应用夹爪命令"]
    F --> H
    H --> A
```

## 源码运行时序图

```mermaid
sequenceDiagram
    participant S as schedules.AsyncRUA
    participant P as NativeRUA adapter
    participant E as execute_turn
    participant C as Simulator controller
    S->>C: 初始化 episode 并采样
    C-->>S: state frames instruction
    S->>P: correct_command 使用 draft
    P-->>S: update 和字段时间戳
    S->>P: forecast_command 预计目标
    P-->>S: 下一预测及耗时
    S->>E: update forecast next_prediction
    E->>C: logical idle provisional blend
    C-->>E: 步数和新观测
    E-->>S: 下一预测等待与状态
```

源码 schedules.py 在取得推理事件时间后推进仿真逻辑时钟，非直接实机并发线程。具体版本见[仓库归档](../../sources/repos/asyncrua.md)。

## 评测与指标

同起点配对、冻结模型、贪心解码（论文表1、6、9）：

| 基准 | 对数 | 同步成功 | 异步成功 | 平均时间（同步→异步） |
|---|---:|---:|---:|---|
| LIBERO | 2000 | 99.45% | 99.30% | 11.47→7.92 s |
| LIBERO-Plus | 10030 | 90.15% | 90.50% | 12.91→9.51 s |
| LIBERO-PRO | 8000 | 77.85% | 79.40% | 14.86→11.59 s |

包含失败与首次等待，排除渲染通讯。后两个基准执行时间实际增加，节省主要来自空闲减少。LIBERO 首轮之后 83.72% 转移无等待；42,811 预测执行轮中约 28.86% 校正超容差。配对试验加速 1.45×，95% bootstrap 区间 1.43–1.46；成功率差区间跨零。

## 工程实践

README 的 demo.py 和 evaluate.py 提供固定初态对照；每轮最多 100 次，控制预算按 suite。验收接口应分别记录采样、预测就绪、校正完成／制动、应用时刻、物理动作结果；尤其测试制动与完整更新同时就绪的情况。未运行 GPU/真机。

## 局限与风险

附录 A.2：推理请求超过 2 s 时耗时仍计入逻辑 episode clock，但仿真停止推进；更新超限还禁用该轮预测与 blending。故不可直接宣称真实环境等待时的连续性。高速运动的错误预测可能先发生接触再制动；论文未提供实机安全验证。不是提高 PD 回路频率，也非 VLA 多步动作块。

## 结论

**异步执行的主要收益来自减少空闲与不必要停稳，不是提升基础 VLM 能力。** 相同模型即可对比，必须同时报告真实执行和推理等待，区分模拟时钟与墙钟。

## 关联页面

- [RUA](../concepts/robot-use-agent.md)
- [机器人 Agent Harness](../methods/robot-agent-harness.md)
- [机器人操作](../tasks/manipulation.md)
- [SPAR](./spar-robot-use-agent.md)
- [Datum](./paper-datum.md)
- [Agentic Robotics 纵深路线](../../roadmap/depth-agentic-robotics.md)

## 参考来源

- [论文通读归档](../../sources/papers/asyncrua-arxiv-2612-35234.md)
- [官方项目](../../sources/sites/asyncrua-project.md)
- [源码归档](../../sources/repos/asyncrua.md)

## 推荐继续阅读

- [附录 A.2 与 D.1](https://arxiv.org/html/2612.35234v1) — 复核时钟和消融口径。
