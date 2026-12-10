---
type: entity
project_id: reembody
tags: [paper, sim2real, cross-embodiment, data-generation, manipulation]
status: complete
updated: 2026-12-10
arxiv: "2612.11007"
project: "https://dagroup-pku.github.io/ReEmbody.github.io/"
code: "https://github.com/DAGroup-PKU/ReEmbody"
summary: "固定任务关系、重用源示范接触，在目标物理与相机模型中重做并验收轨迹，用合成数据训练真实目标机器人。"
original: ../../sources/papers/reembody_arxiv_2612_11007.md
sources:
  - ../../sources/papers/reembody_arxiv_2612_11007.md
related:
  - ../methods/sim2real-transfer-workflow.md
  - ../methods/robot-policy-learning.md
---

# ReEmbody：以零样本数据迁移实现跨本体机器人学习 | ReEmbody: Cross-Embodiment Robot Learning via Zero-Shot Data Transfer

## 一句话定义

ReEmbody 保留源示范的任务关系并重新求解目标机器人动作，经物理验收后同步渲染目标观测，用于目标策略微调。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| IK | Inverse Kinematics | 把目标末端位姿转换成机器人可执行的关节配置 |
| EEF | End Effector | 机械臂执行交互的末端 |
| VLA | Vision-Language-Action | 从观测和指令生成动作的策略 |

## 为什么重要

同样的“开抽屉、放入方块、再关上”，换机械臂以后不应机械复制末端路径：两台机器的可达性、夹持几何和腕部视角会一起变化。它给 [仿真到真机工作流](../methods/sim2real-transfer-workflow.md) 增添了一道可审计的数据准入门槛，也说明 [机器人策略学习](../methods/robot-policy-learning.md) 中“生成轨迹成功”与“视觉策略学会”应分别验收。

## 核心机制与流程

任务族模板先规定对象角色、谓词阈值、事件顺序和末端保持窗口。源场景重建后绑定角色，源动作回放独立提取抓取、接触与时间线。在目标仿真中，编码智能体可修改夹持、关节路线和持续时间，但不能把失败改写成合格。例：抽屉打开量先达到归一化 0.8 才插入方块，最后 0.2 s 关闭量不高于 0.1，并保持方块受支撑。验收后在同一模拟器中从复位重放记录的命令，另滤掉长时间停顿和状态—动作不一致；“独立”指执行状态，不是第二套物理模型。

```mermaid
flowchart LR
    A["源 RGB 与关节动作"] --> B["重建物体并回放接触证据"]
    C["预定义任务族模板"] --> D["绑定对象角色和有序谓词"]
    B --> E["生成目标本体控制器"]
    D --> E
    E --> F["物理与关系诊断"]
    F -->|失败| E
    F -->|准入且复位重放通过| G["目标三视角渲染与动作对齐"]
    G --> H["目标 π₀.₅ 策略微调及独立评测"]
```

## 工程实践

先用官方 FR3 杯叠放样例确认三个相机与动作共用帧序。本地 CPU 运行官方预打包数据检查，4/4 样例通过；未运行仿真资产检查或重渲染。公开样例 FR3 是 16 维状态和动作，S1 则是 32 维状态、22 维动作；不要把两者直接拼接为同一动作训练集。扩大采集前，分别验收任务关系、碰撞与关节边界、复位回放、视角帧同步和最终闭环成功率。

### 源码运行时序图

官方仓库 `DAGroup-PKU/ReEmbody` 提供仿真训练与策略运行入口 `scripts/run_example_pipeline.py`、`stages/02_sim1_to_sim2/rssr_augment/vendor/runtime/rssr_evidence_retrieval.py` 与模块 `stages/02_sim1_to_sim2/rssr_augment/vendor/runtime/agent.py`（检出类/函数 `prepare_portable_scene, cmd_inspect, outcome`）。

```mermaid
sequenceDiagram
    autonumber
    participant CLI as scripts/run_example_pipeline.py
    participant ENV as stages/02_sim1_to_sim2/rssr_augment/vendor/runti
    participant POL as stages/02_sim1_to_sim2/rssr_augment/vendor/runti
    participant SIM as reembody
    CLI->>ENV: Parse args & initialize environment via prepare_portable_scene
    ENV->>SIM: Step physics & sample observations/rewards
    SIM-->>POL: Feed proprioception / visual observation tensor
    POL->>ENV: Compute action via cmd_inspect and log rollout/checkpoint
```

## 公开代码运行时序

以下基于公开 FR3 样例的离线路径，CPU 预览默认不是整段视频。

```mermaid
sequenceDiagram
    participant U as run_example_pipeline.py
    participant X as franka_dual_v1.site_export
    participant C as make_config_v2.py
    participant R as render_site_v2.py
    participant P as 核验与打包工具
    U->>X: 读取已验收的 scene.xml 和 episode.npz
    X-->>U: 导出 Blender source bundle
    U->>C: 由任务和布局生成渲染配置
    C-->>U: 返回 render_config.json
    U->>R: 读取导出包并按配置渲染视角
    R-->>U: 返回关键帧或完整视角视频
    Note over R,P: 完整渲染后可单独调用核验与打包
    P->>P: 核对帧和动作后导出 LeRobot v2.1
```

## 实验与评测

- 真机仅用合成目标数据微调，每任务 20 次：Astribot S1 杯／块／抽屉为 14/20、15/20、18/20（合计 **47/60**）；Franka 双臂为 16/20、16/20、19/20（**51/60**）。同任务 MuJoCo 留出场景分别为 84.0%、90.0%，不能作为真机成绩。
- RoboTwin 2.0 的 16 个任务—本体组合：检查后的程序控制器平均 **67.7% vs 50.9%**，视觉策略 **51.8% vs 33.3%**（对比作者的 RoboTwin 代码生成基线）。Franka 交接尤其能说明差别：程序 98%，视觉策略仅 22%。对照比较的是完整生成流程，不是单变量消融。

## 对比与选型

程序控制器和从程序生成数据微调的视觉策略是两个验收对象。Franka 交接的 98% 与 22% 就说明，验证过的程序轨迹并不自动产生同等表现的视觉策略。

## 结论

跨本体迁移更适合复用目标关系和交互证据，而不是复用动作数值。是否值得扩展取决于目标场景准备成本和生成数据能否转化成闭环策略。

## 局限与风险

零样本的是目标机器人的任务示范，不是免训练、免场景标定或免控制器开发。新任务仍需要模板和对象绑定，新机器人仍需描述、控制接口与相机标定，换场地要重新准备几何、外观和视角。MIT 仓库公开数据管线、资产和四条端到端样例，不含下游 π₀.₅ 训练；不能把样例当作完整训练集。本条目未自行训练或运行真机。

## 关联页面

- [仿真到真机工作流](../methods/sim2real-transfer-workflow.md)
- [机器人策略学习](../methods/robot-policy-learning.md)

## 参考来源

- [原文与源码核对](../../sources/papers/reembody_arxiv_2612_11007.md)
- [固定提交的官方管线手册](https://github.com/DAGroup-PKU/ReEmbody/blob/7c9aa2b43cd29ae5da4bb0140f3771cfb737fa00/docs/PIPELINE.md)

## 推荐继续阅读

先看论文算法 1 和表 1–2，再对照固定提交的管线说明及公开样例清单，确认各阶段能复现到哪一步。
