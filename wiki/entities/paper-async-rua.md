---
type: entity
project_id: async-rua
arxiv: "2612.35234"
project: https://suhzhang.github.io/AsyncRUA/
code: https://github.com/SuhZhang/AsyncRUA
weights: https://huggingface.co/manyuan97/SPAR-9B-RL-LIBERO-Fast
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
| 作者 | Shihua Zhang、Zhenxiong Tan（共同一作），Shizun Wang、Qiuhong Shen、Xinchao Wang（通讯作者） |
| 版本 | arXiv:2612.35234v1（2026-12-21） |
| 代码 | MIT |
| 基座 | 冻结 SPAR-9B-RL-LIBERO-Fast |
| 评测 | MuJoCo / robosuite，20 Hz 控制；vLLM 每个推理引擎一张 NVIDIA H100 |

## 核心原理

原生 RUA 每次接收固定相机与腕部相机画面、实测末端位姿和夹爪宽度、任务指令及交互历史，输出一条 JSON 相对末端命令。平移以 cm 为单位，旋转以 rad 为单位，夹爪宽度字段的符号表示开、合或保持。同步基线在每次动作停稳后采样，等 VLM 完成新指令才移动。

- **Speculative Forecasting（推测式预测）** 在执行当前已确认命令的同时，将其应用到本轮实测状态，估计下一轮起点。用同一冻结 VLM、最近一帧的两路图像和已确认历史生成下一条命令。预测的输入和输出均不写入历史。若已到下一次采样但预测尚未完成，先等剩余预测，再用保存的实测观测请求校正。
- **Command Correction（指令校正）** 在新观测上推理，同一 VLM 把预测 token 作为草稿，按贪婪结果逐段精确验证。发生不匹配时生成自己的 token，重新对齐后可继续验证后续草稿。有效预测可在验证期间先驱动机械臂。完整字段的单轴平移偏差超过 1 cm、单轴旋转偏差超过 0.05 rad 或夹爪符号变化时发出制动信号。若下一控制边界已有完整更新，直接交接。夹爪在预测和制动期间保持，交接才执行更新的夹爪命令。更新目标锚定于本轮采样时的实测位姿，避免重复计算已经走过的位移。
- **Motion Blending（运动衔接）** 在下一预测及时就绪，两个平移段各至少 2 cm、三维转角至多 60°、各旋转分量至多 0.10 rad 且均无夹爪变更时，再检查近点位姿、速度和制动余量。满足条件时提前切换位置目标，暂时保留当前姿态目标。下一轮在运动中采样，并重算预测增量以保持原预测终点。若预测来不及或条件不满足，按普通的到点流程执行。

### 流程总览

```mermaid
flowchart LR
    A["采样双相机与实测状态"] --> B["用真实观测生成更新"]
    D["上一轮的预测"] --> B
    D --> P["有有效预测时先移动，保持夹爪"]
    B -->|"流式完整字段"| G["超容差且更新未完成时制动"]
    P --> G
    B -->|"更新完成"| H["交接到确认目标，应用夹爪命令"]
    G --> H
    B -->|"确认命令、预计终点及最近图像"| F["同一 VLM 预测下一条命令"]
    F -->|"预测及时且轨迹相容"| C["提前切换位置目标"]
    H --> C
    H -->|"普通到点"| A
    C -->|"运动中采样"| A
    F -->|"保留到下一轮"| D
```

## 源码运行时序图

```mermaid
sequenceDiagram
    participant M as evaluate.py
    participant S as schedules.AsyncRUA
    participant P as adapters.fast_action
    participant E as schedules.execute_turn
    participant C as SimulatorCall / controller
    M->>S: evaluate 调用 schedule.run
    S->>C: 以 suite、task、trial 初始化并采样
    C-->>S: 实测状态、图像和任务指令
    loop 每一轮
        S->>P: correct_command（首轮空草稿）
        P-->>S: 更新、推理耗时及字段时间戳
        opt 有后续轮次
            S->>P: forecast_command（估计的目标状态）
            P-->>S: 下一预测及耗时
        end
        S->>E: 传入更新、前一预测与下一预测
        E->>C: 用推理事件时间推进等待、制动、衔接与执行
        C-->>E: 步数、下一观测和终止状态
        E-->>S: 下一观测、本轮等待、下一预测剩余等待
    end
    S-->>M: episode 指标
```

源码 schedules.py 在取得推理事件时间后推进仿真逻辑时钟，非直接实机并发线程。具体版本见[仓库归档](../../sources/repos/asyncrua.md)。

## 评测与指标

arXiv v1 表 1、6、9 共报告 **20,030 对**同初始状态试验。对照为逐条观测、等待、执行的同步 RUA。两组都用冻结的 SPAR-9B-RL-LIBERO-Fast，贪婪解码，在 vLLM 中每引擎使用一张 H100。BF16 由官方 README 标明，公开 Fast 适配器也显式设为 `bfloat16`。

## 同步与异步执行对比

| 基准 | 对数 | 同步成功 | 异步成功 | 平均回合耗时（同步→异步） | 加速比 |
|---|---:|---:|---:|---:|---:|
| LIBERO | 2,000 | 99.45% | 99.30% | 11.47 → 7.92 s | 1.45× |
| LIBERO-Plus | 10,030 | 90.15% | 90.50% | 12.91 → 9.51 s | 1.36× |
| LIBERO-PRO | 8,000 | 77.85% | 79.40% | 14.86 → 11.59 s | 1.28× |

加速比取两组**未四舍五入的全回合平均耗时**之比。逻辑时钟从首帧观测起算，纳入等待首条命令、失败回合及制动，排除渲染和通信耗时。每回合最多 100 轮，20 Hz 控制下 Spatial、Object、Goal、Long 分别限 330、420、450、780 步，含空闲步；达到成功条件或步数上限即停止计时。表 1 也列出双方均成功子集（Joint），三组仍更快。表 9 中 Plus 和 PRO 的执行时间增加，总时间下降来自更大的空闲节省。

LIBERO 首轮之后 83.72% 的动作衔接无等待。42,811 个已开始执行预测的轮次中，28.86% 的校正超容差。表 7 的 LIBERO 配对 bootstrap 给出加速比 95% 区间 1.43–1.46×，成功率差为 −0.15 个百分点，95% 区间为 −0.60 至 +0.30 个百分点。

## 结论

在这三个配对仿真基准上，冻结同一 RUA 后改变执行调度，减少了全回合平均时间，三组总体成功率变化介于 −0.15 和 +1.55 个百分点。

- 用同模型、同初态、同预算的同步执行做对照，同时报告全回合及双方均成功回合耗时。
- 将等待首条命令、等待预测、等待校正和运动分开记录，以定位异步带来的收益。
- 接入新模型时，测量预测就绪时间相对当前动作剩余时间的分布，并检查可用的流式字段时间戳。
- 把仿真结果用于设计验证，独立测量真机通信、制动和意外接触风险。

## 工程实践

无需再训练适用于已有可用原生 RUA 的情况：模型能根据图像和状态快速输出一条可解析的相对末端命令，控制器能估计动作终点、接受中途更新及制动。兼容 SPAR Fast 提示和动作协议的检查点可以用 `--model` 替换；其他 RUA 需实现 `NativeRUA` 适配器，处理历史、解析和流式字段时间戳，并接入草稿验证才能复用全部机制。长推理前缀或经常晚于当前动作结束的预测会侵蚀收益（论文附录 D.3）。

官方公开 MIT 评测与模拟控制代码、SPAR Fast 权重和三套上游基准的安装入口。项目页公开的是选定的仿真回放。原始 20,030 对逐回合日志未在核对的公开入口中找到，`episodes.jsonl` 需自行重跑生成。详见[源码与数据归档](../../sources/repos/asyncrua.md)。

## 局限与风险

附录 A.2 规定，请求超过 2 s 时相应等待仍计入逻辑时钟，等待期间不推进仿真；若超限的是更新请求，还禁用本轮的预测动作执行与 Motion Blending。论文的三组结果与项目演示均来自仿真，未提供真机定量评测或实机示范。高速下错误预测可能在制动生效前接触物体。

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
