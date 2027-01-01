---
type: entity
project_id: robosimready
tags: [paper, benchmark, simulation, real2sim, uiuc]
status: complete
updated: 2027-01-01
arxiv: "2612.00957"
project: "https://robosimready.github.io/"
code: "https://github.com/RoboSimReady/code"
summary: "用可执行的物理和交互测试检验编码智能体从真实观测构建的仿真资产，并将外观几何保真度单独量化。"
original: ../../sources/papers/robosimready-arxiv-2612-00957.md
sources:
  - ../../sources/papers/robosimready-arxiv-2612-00957.md
related:
  - ./paper-visioncoder.md
  - ../methods/sim2real-transfer-workflow.md
  - ../methods/robot-policy-learning.md
---

# RoboSimReady：编码智能体能从实景观测构建机器人可用的仿真吗？ | RoboSimReady: Can Coding Agents Construct Simulation from Real Observation for Robot Interaction?

## 一句话定义

RoboSimReady 是一套横跨 MuJoCo 和 Isaac Sim 的 Real2Sim 评测，给编码智能体房间视频、物体观测或机器人示范，让它提交原生资产，再执行物理和交互检查。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| MJCF | MuJoCo XML Format | MuJoCo 场景和动力学模型格式 |
| USD | Universal Scene Description | Isaac Sim 使用的场景描述格式 |
| SSIM | Structural Similarity Index Measure | 外观相似度指标之一，不决定物理可用性 |

## 为什么重要

画面像真实场景不代表门能打开、抓取能发生或已录轨迹可重放。这个基准把资产交付要求具体化：可加载、稳定、有合理的碰撞和物理、清单能映射到真实仿真身体，以及机器人确实能交互。它可以补充 [仿真到真机流程](../methods/sim2real-transfer-workflow.md) 的资产验收，但本身不验证下游 [机器人策略学习](../methods/robot-policy-learning.md) 或迁移收益。

## 核心机制与流程

房间轨道给一次走访视频和尺度锚；物体轨道区分刚体图片与可变形物体的观测；示范轨道给两路标定外部视频与任务指令，保留关节轨迹供评测端重放。评测把视觉和几何保真度与物理、交互判据分开；用已知正常资产及故意损坏的对应资产验证规则能检出具体缺陷。

```mermaid
flowchart LR
    A["实景观测与轨道合同"] --> B["编码智能体提交引擎原生模型和对象清单"]
    B --> C["加载与清单解析"]
    C --> D["静置、跌落、碰撞与物理检查"]
    C --> E["单独测量外观与几何"]
    D --> F["脚本任务、抓取或留出示范重放"]
    F --> G["分项报告与失败原因"]
```

## 工程实践

先固定模拟器版本和条目，再分别建立正常对照与单项损坏对照，如错误关节或丢失碰撞体。检查轴不宜混在单个分数：先验收加载、物理和动作，再单列外观。官方仓库列有公开数据、冻结配置、评测程序及运行记录入口，完整数据下载和 CUDA 渲染不属于本次静态核验。

### 源码运行时序图

官方仓库 `RoboSimReady/code` 提供仿真训练与策略运行入口 `src/robosimready/evaluation/demos/media.py`、`src/robosimready/evaluation/demos/rules.py` 与模块 `src/robosimready/evaluation/demos/scenes.py`（检出类/函数 `camera_to_base, frames, violations`）。

```mermaid
sequenceDiagram
    autonumber
    participant CLI as src/robosimready/evaluation/demos/media.py
    participant ENV as src/robosimready/evaluation/demos/rules.py
    participant POL as src/robosimready/evaluation/demos/scenes.py
    participant SIM as imageio
    CLI->>ENV: Parse args & initialize environment via camera_to_base
    ENV->>SIM: Step physics & sample observations/rewards
    SIM-->>POL: Feed proprioception / visual observation tensor
    POL->>ENV: Compute action via frames and log rollout/checkpoint
```

## 核心信息

| 项目 | 内容 |
|---|---|
| 机构 | 伊利诺伊大学厄巴纳-香槟分校（UIUC） |
| 原文版本 | arXiv:2612.00957v1 |
| 轨道 | Scene、Object、Demonstration Real2Sim |
| 引擎 | MuJoCo 4.0.0 与 Isaac Sim 6.2.0 |

## 公开代码运行时序

以下以场景轨道为例，对照固定提交的 [CLI](https://github.com/RoboSimReady/code/blob/7f2aa14ccc7b4cc00722b3872acb6c705f3f307f/src/robosimready/cli.py) 与 [评测实现](https://github.com/RoboSimReady/code/blob/7f2aa14ccc7b4cc00722b3872acb6c705f3f307f/src/robosimready/evaluation/scenes/evaluate.py)。这不是本地运行记录。

```mermaid
sequenceDiagram
    participant U as 评测者
    participant C as CLI resolve
    participant E as 场景评测
    participant A as 引擎适配器
    participant R as report.json
    U->>C: evaluate 运行目录或提交目录和 item ID
    C->>C: 从清单确认轨道并解析引擎
    C->>E: 分派评测
    E->>E: 对照冻结协议、参考数据校验和及引擎版本
    E->>A: 读取提交并初始化检查
    alt 加载或清单解析失败
        E->>R: 写入可加载性失败与任务原因
    else 成功加载
        E->>A: 量化几何、渲染与物理表现
        E->>A: 在允许条件下尝试机器人任务
        E->>R: 写入分项结果及证据目录
    end
```

## 实验与评测

- 论文包含 100 个房间、105 个物体、120 条示范；公开部分分别是 86 个房间、50 个物体、88 条示范。不同的 15／30／45 分钟预算独立启动，不是延长同一会话。
- 表 2 在全项参评的六种智能体中，Claude Opus 5.5 的 45 分钟综合分最高：MuJoCo **43/100**（95% bootstrap 区间 40–47），Isaac Sim **42/100**（40–45）。这是三轨综合分，不是交互任务成功率。
- 房间交互项最高分为 MuJoCo **13**、Isaac Sim **29**，重放项最高分 **13**。能抵达交互点和能正确操作是不同结果。表 4 的 GPT-6 Astra 仅跑私有项，不与主表全项直接排序。

## 对比与选型

已有几何指标仍用于测外观，但不能替代可执行的物理测试。比较不同智能体时应逐项对齐轨道、模拟器、时间预算和公开或私有划分。

## 结论

把「看起来对」与「执行起来对」分别写成能失败的测试，才适合用仿真资产支撑后续机器人训练。

## 局限与风险

交互依赖脚本、辅助初始位置及开环示范重放，未评估学得策略迁移到真实机器人的收益；私有子集未公开。公开仓库没有根目录许可证文件，不能把论文许可等同代码或第三方资产许可。

## 关联页面

- [VisionCoder](./paper-visioncoder.md)：利用仿真资产行为监督智能体重建，物理门控 RL 与本基准的实景资产验收互补。

- [仿真到真机流程](../methods/sim2real-transfer-workflow.md)
- [机器人策略学习](../methods/robot-policy-learning.md)
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md)

## 参考来源

- [论文与源码核对归档](../../sources/papers/robosimready-arxiv-2612-00957.md)
- [官方项目页](https://robosimready.github.io/)

## 推荐继续阅读

先读 [仿真到真机流程](../methods/sim2real-transfer-workflow.md) 的底层验收，再看 [机器人策略学习](../methods/robot-policy-learning.md) 的下游评测协议。
