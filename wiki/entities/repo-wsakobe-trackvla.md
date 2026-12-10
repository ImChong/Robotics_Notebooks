---
type: entity
status: complete
project_id: repo-wsakobe-trackvla
updated: '2026-12-10'
tags:
- repo
- github
summary: ShaoanWang/TrackVLA 的独立仓库级详情；收录 CoRL 2025 具身视觉跟踪基准 EVT-Bench、定制 Habitat 环境扩展 `evt_bench`、基线与 UniNaVid 评测入口 `run.py` 及当前训练代码未开放边界。
code: https://github.com/ShaoanWang/TrackVLA
repository_owner: ShaoanWang
original:
- ../../sources/repos/repo-wsakobe-trackvla.md
sources:
- ../../sources/repos/repo-wsakobe-trackvla.md
related:
- ../methods/vla.md
- ../methods/robot-policy-learning.md
---

# TrackVLA 仓库详情 | ShaoanWang/TrackVLA

## 一句话定义

`ShaoanWang/TrackVLA`（原收录入口 `wsakobe/TrackVLA`）是 CoRL 2025 论文《TrackVLA: Embodied Visual Tracking in the Wild》的官方开源代码库，当前版本聚焦于构建 Habitat 具身视觉跟踪评测基准 EVT-Bench 与评测脚本。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| VLA | Vision-Language-Action | 结合视觉观测、语言指令与动作输出的控制范式 |
| EVT-Bench | Embodied Visual Tracking Benchmark | 本仓库基于 Habitat 实现的行人/动态目标具身视觉跟踪评测基准 |
| CoRL | Conference on Robot Learning | 2025 年录用 TrackVLA 论文的机器人学习学术会议 |
| GT | Ground Truth | `GTBBoxAgent` 基线中所依赖的仿真器真值边界框观测 |

## 为什么重要

传统多目标跟踪停留在被动图像框预测，缺乏主动移动与避障闭环验证。`ShaoanWang/TrackVLA` 通过在 `habitat-sim` 与 `habitat-lab` 中集成动态人物/人形智能体轨迹动作（`OracleNavAction_wopddl`）与跟踪成功/碰撞评测指标，为具身主动目标跟踪研究提供了统一的仿真评测脚手架。

## 核心机制与资料入口

根据提交 `c69f9d98` 的源码分析，仓库围绕评测环境扩展与双智能体评测调度器展开：

1. **EVT-Bench 环境扩展（`evt_bench/` & `habitat-lab/`）**：仓库内嵌定制版 `habitat-lab`，并在 `evt_bench/` 中通过 `@registry` 注册专用环境 `TrackEnv`、动力学导航动作 `OracleNavAction_wopddl`（`additional_action.py`，基于 `HumanoidRearrangeController` 与 `habitat_sim.ShortestPath` 驱动人形目标移动）以及传感器/指标组件（`additional_sensor.py`、`additional_metric.py` 注册 `DidMultiAgentsCollide`、`HumanCollision`、`DistanceToLeader`、`HumanDistanceToGoal`、`HumanFollowing`）。
2. **评测入口与调度（`run.py`）**：通过 `argparse` 接收 `--run-type`、`--agent-type`、`--model-path` 等参数，经 `run_exp` 按 `agent_type` 实例化 `UniNaVid_Agent`（`eval_uninavid.sh` -> `agent_uninavid.py`）或 `GTBBoxAgent`（`eval_baseline.sh` -> `baseline_agent.py`）；注意 `run_type == "train"` 分支直接抛出 `ValueError("Not supported now")`，当前提交未开放端到端训练流水线。
3. **数据获取与指标汇总**：提供 `download_humanoid_data.py` 获取人物资产及 `analyze_results.py` 汇总评测日志输出。

### 项目流程

```mermaid
flowchart LR
    A["场景与资产准备 (download_humanoid_data.py / habitat-sim 0.3.1)"] --> B["EVT-Bench 环境与指标 (evt_bench/ + habitat-lab/)"]
    B --> C["评测入口调度 (eval_*.sh -> run.py)"]
    C --> D["UniNaVid_Agent (agent_uninavid.py)"]
    C --> E["GTBBoxAgent 基线 (baseline_agent.py)"]
    D --> F["闭环交互与结果统计 (analyze_results.py)"]
    E --> F
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    actor User as "用户 (eval_uninavid.sh / eval_baseline.sh)"
    participant Run as "评测主入口 (run.py)"
    participant Agent as "智能体 (UniNaVid_Agent / GTBBoxAgent)"
    participant Env as "跟踪环境 (evt_bench TrackEnv)"
    participant Action as "人形目标控制器 (additional_action.py)"
    participant Metric as "评测指标 (additional_metric.py)"

    User->>Run: "启动评测并传入 --exp-config、--agent-type 与 --model-path"
    Run->>Run: "run_exp 校验 run_type (仅支持 eval，train 抛出异常)"
    Run->>Env: "初始化 habitat_sim 场景与 TrackEnv 观测空间"
    Run->>Agent: "实例化 UniNaVid_Agent 或 GTBBoxAgent"
    loop "每个 Episode 仿真步"
        Env->>Action: "OracleNavAction_wopddl 驱动行人目标沿最短路径移动"
        Env-->>Agent: "提供当前帧 RGB/深度或真值边界框观测"
        Agent-->>Env: "输出底层导航动作指令"
        Env->>Metric: "更新 DistanceToLeader / HumanCollision / HumanFollowing"
    end
    Run-->>User: "输出评测日志供 analyze_results.py 汇总"
```

图依据：`run.py`、`eval_uninavid.sh`、`eval_baseline.sh`、`agent_uninavid.py`、`baseline_agent.py`、`evt_bench/additional_action.py`、`evt_bench/additional_metric.py`。

## 工程实践

- **外部依赖与版本边界**：评测深度绑定 `habitat-sim==0.3.1` 与仓库自带的 `habitat-lab` 目录，运行 `UniNaVid_Agent` 还需按说明外接 `Uni-NaVid` 依赖与对应模型权重。
- **许可条款混合情况**：仓库根目录无独立 `LICENSE` 文件，README 声明本项目数据/代码采用 CC BY-NC-SA 4.0（禁止商业用途并要求相同方式共享），而内嵌子仓 `habitat-lab/setup.py` 声明为 `MIT`；复用前需分别确认各组件许可范围。
- **当前开放范围**：截至提交 `c69f9d98`，`run.py` 中的 `train` 路径尚未支持，工程上主要用作 EVT-Bench 仿真评测与推理脚手架。

## 局限

本文档是对提交 `c69f9d98`（完整哈希 `c69f9d98a73c8c9d16c7cf49351354c32d8bc0cd`）的静态核对记录，而非运行或基准测试报告；本次核对未安装 `habitat-sim==0.3.1`、下载人形数据资产或复现论文评测指标，亦不构成法律层面的许可审计结论。

## 关联页面

- [vla](../methods/vla.md)
- [robot-policy-learning](../methods/robot-policy-learning.md)

## 参考来源

- [上游 GitHub](https://github.com/ShaoanWang/TrackVLA)
- [核对的 README](https://github.com/ShaoanWang/TrackVLA/blob/c69f9d98a73c8c9d16c7cf49351354c32d8bc0cd/README.md)
- [run.py](https://github.com/ShaoanWang/TrackVLA/blob/c69f9d98a73c8c9d16c7cf49351354c32d8bc0cd/run.py)
- [evt_bench/additional_action.py](https://github.com/ShaoanWang/TrackVLA/blob/c69f9d98a73c8c9d16c7cf49351354c32d8bc0cd/evt_bench/additional_action.py)
- [evt_bench/additional_metric.py](https://github.com/ShaoanWang/TrackVLA/blob/c69f9d98a73c8c9d16c7cf49351354c32d8bc0cd/evt_bench/additional_metric.py)
- [档案与版本信息](../../sources/repos/repo-wsakobe-trackvla.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
