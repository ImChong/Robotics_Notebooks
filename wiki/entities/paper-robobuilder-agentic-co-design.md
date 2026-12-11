---
type: entity
project_id: mit-robobuilder-agentic-co-design
tags: [paper, robotics, robot-design, mujoco, sim-to-real, benchmark, coding-agent]
status: complete
updated: 2026-12-10
arxiv: "2611.23855"
project: "https://ghadinehme.com/robobuilder.github.io/"
code: "https://github.com/ghadinehme/RoboBuilder"
summary: "MIT RoboBuilder 让编程智能体从标准零件和可选打印件共同设计机器人结构与开环电机程序，通过校准的 MuJoCo 仿真筛选，再用人工搭建后的真实失败录像指导改型。"
original: ../../sources/papers/robobuilder_agentic_co_design_arxiv_2611_23855.md
sources:
  - ../../sources/papers/robobuilder_agentic_co_design_arxiv_2611_23855.md
related:
  - ../methods/parametric-cad-workflow.md
  - ../methods/coding-agent-verification-loops.md
  - ./paper-draft-parametric-robot-design.md
institutions:
  - mit
---

# RoboBuilder: Agentic Robot Co-Design with Real-world Video Feedback in the Loop · 用真机视频反馈迭代机器人软硬件协同设计

## 一句话定义

Ghadi Nehme、Dahyun Nam、Akshay Govind Srinivasan 和 Faez Ahmed（MIT）提出的台架基准：给定障碍、零件库存和仿真预算，编程智能体同时设计机械结构和定时电机程序，实物失败后根据录像重新设计。与同名的精密装配基准不同，本节点仅对应 arXiv:2611.23855。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| CAD | Computer-Aided Design | 可选打印件由 CadQuery 程序定义 |
| CLI | Command-Line Interface | 任务、校验、仿真和计分入口 |
| IR | Infrared | 真机控制通过红外发送电机命令 |
| GA | Genetic Algorithm | 对照中的遗传搜索 |

## 为什么重要

在固定机器人上校准仿真器与在仿真器中发明新机器人不同：改了车轮、传动或承载结构，失效模式也会变。论文初期 15 个仿真通过方案实物全部失败，说明仅有仿真分数不足以验收可制造性和可迁移性。

## 核心原理与方法

- **Bench：** 10 种障碍各有 3 个难度。Cross 先用库存零件，Cross+Print 可加一种打印件类型；Light/Fast 分别优化质量与时间；All-in-one 要同一机体挑战 10 种一级障碍，但允许每项有不同电机程序。
- **Sim：** 先用公开几何、质量与电机数据做初版，再由人工按智能体建议实测摩擦、扣件等，并用训练和验证录像筛选仿真修订。MuJoCo 显式建模可脱扣连接、柔顺支撑、齿轮打滑和电机扭矩–转速关系。
- **Lab / Loop：** 人工搭建、录像和复测，真机仍执行预定电机程序。失败录像用于定位原因；必要时在该智能体自己的仿真副本中小范围修改参数，再挑选通过仿真的改型。视频是**设计迭代反馈**，不是运行时视觉闭环。

```mermaid
flowchart TD
  A["障碍、零件库存、预算"] --> B["智能体写结构和电机脚本"]
  B --> C["静态校验和校准仿真"]
  C -->|未通过| B
  C -->|通过| D["人工装配并进行真机试验"]
  D -->|实物通过| E["记录结果和录像"]
  D -->|实物失败| F["回看录像：查找建模误差或结构问题"]
  F --> G["必要时修改仿真副本；重做设计"]
  G --> C
```

## 工程实践

本地从仓库参考结果运行 `score` 重算四个总分（76.4、57.6、55.1、44.3）；`task ramp 1` 返回任务定义，`validate` 接受作者斜坡设计（29 件、379.89 g，无严重审查项）。这三项是 CPU 静态检查和离线重计分，没有运行 MuJoCo、生成新设计或实物复测。

### 源码运行时序图

官方仓库 `ghadinehme/RoboBuilder` 提供基准运行与评测脚本 `scripts/run_reference_agents.sh`、`robobuilder/agent_cli.py` 与 `real_world/controller/launch.sh`（检出入口符号 `call, main, load_params`）。

```mermaid
sequenceDiagram
    autonumber
    participant RUN as scripts/run_reference_agents.sh
    participant HARN as robobuilder/agent_cli.py
    participant AGT as real_world/controller/launch.sh
    participant MET as numpy
    RUN->>HARN: Load benchmark manifest and task suite via call
    HARN->>AGT: Dispatch task observation and query main
    AGT-->>HARN: Output predicted action / trajectory trace
    HARN->>MET: Compute task metrics and export evaluation report
```

## 源码运行时序

在 [官方代码固定版本](https://github.com/ghadinehme/RoboBuilder/tree/5d8ebfc07a7e99ed870d1777f53cd2ef59fec84a)，`robobuilder.cli:main` 的 `check` 调用 `simulate.verdict`；单次 `simulate` 不是正式通过判定。普通仿真子进程入口是 `robobuilder.sim.run`，带打印件规格时走 `robobuilder.printed.sim`。正式判定要求无严重设计审查问题，且普通、两次初始扰动仿真都通过。

```mermaid
sequenceDiagram
  participant U as CLI check
  participant V as simulate.verdict
  participant X as validate
  participant S as MuJoCo 子进程
  U->>V: 设计 JSON、障碍及难度
  V->>X: 注册可选打印件并检查库存和装配
  X-->>V: 合规性与严重审查项
  alt 设计不合规
    V-->>U: 拒绝并给出原因
  else 设计合规
    V->>S: 普通和两次扰动，分别运行
    S-->>V: result.json 和每次是否通过
    V-->>U: 三次全过且无严重审查项才通过
  end
```

## 评测与对比

| 指标 | 论文口径 |
|---|---|
| 规模 | 4 个编程智能体，16,427 次仿真，12,774 个不同设计，人工搭建 135 台次，461 段配对实物录像 |
| 已通过仿真的方案在真机上通过 | 校准仿真器后，三个难度合计 57/86（66%）；难度 1、2 合计为 73%，不等于单次试验成功率 |
| 同一障碍的改型复测 | 难度 1、2 的失败方案从 18 个降至 5 个，减少 72%；对应真机通过率 73% → 93% |
| 单机与对照 | 同一机体最多跨过 10 种一级障碍中的 6 种；给定预算的全库存搜索对照难以找到编程智能体生成的机构，不能外推到所有优化算法 |

## 局限与结论

73% → 93% 是看过失败后在同一障碍上修复的结果，不是新硬件、未见环境的零样本迁移。初版与校准后的通过队列也不是同一批；仿真未通过的设计不做实物验证，Light/Fast 不进入标准真机比较。固定机位和台架测量无法唯一辨识所有参数，单案例修订未在独立录像上验证；作者没有单独归因改型和仿真修订各自的贡献。人工装配、测试和修复用时估计约 240 小时。

## 关联页面

- [参数化 CAD 流程](../methods/parametric-cad-workflow.md)：建模、约束与检查；RoboBuilder 把可选打印件接入库存式装配。
- [Coding Agent 验证闭环](../methods/coding-agent-verification-loops.md)：用可核验的执行反馈迭代；本案例增加实物证据。
- [Draft 参数化机器人设计](./paper-draft-parametric-robot-design.md)：面向参数化机器人仿真生成；并非该库存与录像基准。
- [具身大模型评测基准选型闭环](../overview/hub-embodied-eval-benchmark.md)：并列记录仿真验证、实物验证与同任务改型结果。

## 参考来源

- [归档：论文、项目、源码和数据](../../sources/papers/robobuilder_agentic_co_design_arxiv_2611_23855.md)
- [论文全文](https://arxiv.org/html/2611.23855v1) · [项目主页](https://ghadinehme.com/robobuilder.github.io/) · [数据集](https://huggingface.co/datasets/DeCoDELab/RoboBuilder)

## 推荐继续阅读

- 先看附录 H 的任务和零件约束，再读附录 D 与 G，比较同一任务改型复测与新设计的仿真迁移。
