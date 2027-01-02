---
type: entity
tags: [paper, humanoid, soccer, robocup, team-coordination, perception, model-based, humanoid-paper-notebooks, ucla]
status: complete
updated: 2027-01-02
arxiv: "2512.09431"
summary: "ARTEMIS（arXiv:2512.09431）：UCLA RoboCup 2024 Adult-Size 人形足球冠军系统——立体视觉+CLAP 定位、DAVG+cf-MPC 避障导航、集中式 behavior planner 协调角色与射门，与 swarm 去中心化群控形成对照。"
original: ../../sources/papers/artemis_humanoid_soccer_team_coordination_arxiv_2512_09431.md
sources:
  - ../../sources/papers/artemis_humanoid_soccer_team_coordination_arxiv_2512_09431.md
  - ../../sources/papers/humanoid_pnb_a-hierarchical-model-based-system-for-high-perfo.md
related:
  - ../queries/robot-perception-stack-selection-loop.md
  - ../tasks/humanoid-soccer.md
  - ../concepts/humanoid-multi-robot-coordination.md
  - ./paper-humanoid-soccer-swarm-intelligence.md
  - ./paper-notebook-soccerdiffusion-toward-learning-end-to-end-human.md
  - ./paper-notebook-learning-soccer-skills-for-humanoid-robots.md
  - ../overview/paper-notebook-category-05-locomotion.md
  - ../overview/humanoid-paper-notebooks-index.md
  - ../../roadmap/depth-humanoid-soccer.md
authors:
  - "Quanyou Wang"
  - "Mingzhang Zhu"
  - "Ruochen Hou"
  - "Kay Gillespie"
  - "Alvin Zhu"
  - "Shiqi Wang"
  - "Yicheng Wang"
  - "Gaberiel I. Fernandez"
  - "Yeting Liu"
  - "Colin Togashi"
  - "Hyunwoo Nam"
  - "Aditya Navghare"
  - "Alex Xu"
  - "Taoyuanmin Zhu"
  - "Min Sung Ahn"
  - "Arturo Flores Alvarez"
  - "Justin Quan"
  - "Ethan Hong"
  - "Dennis W. Hong"
---

# ARTEMIS：A Hierarchical, Model-Based System for High-Performance Humanoid Soccer

**ARTEMIS**（*Advanced Robotic Technology for Enhanced Mobility and Improved Stability*，arXiv:2512.09431，UCLA RoMeLa 等）是 **RoboCup 2024 Adult-Size Humanoid Soccer 冠军** 的软硬件一体方案：成人尺寸 QDD 人形、in-gait 大力踢球、立体视觉感知，以及 **集中式 behavior planner** 驱动的 **多机战术协调**（角色、射门、避障导航）。

> 署名核对（2027-01-02）：[arXiv:2512.09431v1 作者元数据](https://arxiv.org/abs/2512.09431v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

**用强感知把球和队友都看见，用 MPC 躲开对手和边界，再用集中行为管理器决定谁进攻谁防守——把单机 RL 射门技能嵌进能打赢真机联赛的全栈。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| ARTEMIS | Advanced Robotic Technology for Enhanced Mobility and Improved Stability | 本文 UCLA 成人尺寸人形足球平台 |
| CLAP | — | 几何定位模块；融合场地标志与惯性估计位姿 |
| cf-MPC | Collision-free Model Predictive Control | 无碰撞模型预测跟踪中层导航 |
| DAVG | Dynamic Augmented Visibility Graphs | 动态可见图路径规划 |
| QDD | Quasi-Direct-Drive | 准直驱高扭矩关节，支撑动态踢球与行走 |
| ROS 2 | Robot Operating System 2 | 感知/定位/导航/行为高层节点通信框架 |

## 为什么重要（含群控视角）

- **真机国际赛冠军验证：** 相对 [Swarm 人形足球](paper-humanoid-soccer-swarm-intelligence.md) 的 Webots 仿真，ARTEMIS 在 **Adult-Size 对抗赛** 证明 **集中式战术栈 + 强感知** 路线可夺冠。
- **明确处理队友/对手：** 检测管道输出 **球、球门、队友、对手**；cf-MPC 把其他机器人当作 **移动障碍**——这是群控与单机射门 RL 的核心差异。
- **指出 RL 技能模块的嵌入位：** 论文批评近年 deep RL 足球技能 **未建模队友/对手**，必须外包给手工栈；ARTEMIS 提供 **可嵌入的完整架构** 参照。
- **Paper Notebooks 待深读：** 姊妹仓库 PROGRESS 仍标记待深读；本页基于 arXiv 一手论文 **群控相关章节** 策展（非深读笔记全文）。

## 方法栈

| 层级 | 模块 | 作用 |
|------|------|------|
| 感知 | ZED 2 立体 + 检测管道 | 球、球门、队友、对手与近距障碍 |
| 定位 | CLAP 几何融合 | 场地标志 + 惯性估计全局位姿 |
| 中层导航 | DAVG 路径 + cf-MPC 跟踪 | 动态避障、无碰撞轨迹跟踪 |
| 高层群控 | Behavior planner + Kick/Neck Manager | 角色、desired pose、射门与视线决策 |
| 低层执行 | 1 kHz SHM 全身控制 | in-gait 行走与大力踢球 |

参考 **仅参与训练奖励塑形** 的 RL 技能模块可嵌入 Kick Manager；论文强调近年 deep RL 足球技能多未建模队友/对手，需外包给上述手工栈。

## 核心机制

ARTEMIS 将高压对抗下的全身控制与团队合作拆分为五层模型基流水线：顶层集中式 `Behavior planner` 与 `Kick/Neck Manager` 统管角色分配、跑位、视线扫描和射门授权；中层由动态增强可见图（DAVG）规划绕开队友和对手的全局无碰撞轨迹，交给 `cf-MPC` 跟踪；定位模块 CLAP 融合视觉场地线条标志与惯性里程计；底层 1 kHz 共享内存全身控制器在高速步态中并发执行无停顿踢球（in-gait kicking），并通过 ZED 2 深度点云保证近距避障。

## 工程实践

- **在全栈中渐进替换学习模块**：论文指出可将纯 RL 学习出的踢球或抗扰技能模块以技能插槽方式嵌入 Kick Manager，但全局角色抢点、队友避障及裁判机制交互仍保留模型基安全保障与可见图约束。
- **低层高频率共享内存总线**：对 Adult-Size 级大惯量 QDD 双足平台，底层控制须跑在 ~1 kHz 共享内存环内以吸收高速迈步和强踢冲击。

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 系统架构（群控相关）

```mermaid
flowchart TB
  subgraph perc ["感知 · ~60 Hz"]
    zed["ZED 2 立体"]
    det["球·标志·队友·对手"]
    prox["深度近距障碍"]
    zed --> det
    zed --> prox
  end

  subgraph loc ["定位"]
    clap["CLAP 几何融合"]
    det --> clap
  end

  subgraph mid ["中层导航"]
    davg["DAVG 路径"]
    mpc["cf-MPC 跟踪"]
    clap --> davg --> mpc
  end

  subgraph high ["高层 · 群控核心"]
    mem["赛况记忆"]
    pred["短视界运动预测"]
    role["角色·位姿·射门决策"]
    kickm["Kick Manager"]
    neckm["Neck Manager"]
    mem --> pred --> role
    role --> kickm
    role --> neckm
  end

  subgraph low ["低层 · 1 kHz SHM"]
    wbc["全身行走 / in-gait kick"]
  end

  mpc --> high
  high --> low
```

- **Behavior planner：** 根据 evolving game state 选 **desired pose、角色、kick**；与 kick/neck manager 分工。
- **通信：** 论文侧重 **机载视觉互见**；非 SPL 式极限 WiFi 拍卖（见 [人形多机协调](../concepts/humanoid-multi-robot-coordination.md) 三线对比）。

## 实验与评测

- **RoboCup 2024 Adult-Size：** 冠军；真机对抗下 in-gait 踢球、避障与战术切换。
- **受控实验：** 论文另报告定量/定性消融（细节见 arXiv 正文 §IV–VII）。
- **与 swarm 论文不可直接比数值：** 联赛规则、机体尺寸、对手强度不同；选型应看 **部署形态**（真机联赛 vs 仿真 swarm 基准）。

## 与其他工作对比

| 维度 | ARTEMIS（本文，arXiv:2512.09431） | [Swarm ACO+flocking（Sensors 2025）](./paper-humanoid-soccer-swarm-intelligence.md) | SPL DWM+DTA（arXiv:2401.15026） |
|---|---|---|---|
| **决策拓扑** | 单机集中 `Behavior planner`（每机自主，战术逻辑集中设计） | 全去中心化 ACO + flocking | 分布式市场拍卖 + Voronoi |
| **通信机制** | 队友/对手主要靠机载视觉检测（ZED 2 + CLAP），非重点依赖通信 | 周期性 UDP 状态 | 极低带宽事件通信 |
| **验证形态** | **RoboCup 2024 Adult-Size 真机国际赛冠军** | Webots 仿真为主 | NAO 真机 RoboCup |
| **核心强项** | 感知–导航（DAVG+cf-MPC）–1 kHz 全身控制一体化与成人尺寸动态对抗 | 角色重分配快、丢包与故障容忍 | 规则驱动下的极限低通信协调 |

- **vs 纯单机 Deep RL 足球技能（论文 §I 所指如 Booster 2025、Haarnoja 2024）：** 近年单机 RL 技能多聚焦追球射门，策略内部未建模队友、对手避障与团队角色；ARTEMIS 可将这类 RL 技能嵌入 `Kick Manager`，由模型基中层 `DAVG + cf-MPC` 将其他机器人作为移动障碍统一规避。
- **vs 同实验室导航演进 [RAVEN](./paper-raven-rl-adaptive-visibility-graph-mpc.md)：** RAVEN 在 ARTEMIS 的 DAVG+cf-MPC 导航骨干基础上引入 RL 自适应障碍膨胀，用于吸收感知延迟与跟踪误差。
- **对比读法：** 三类多机路线见 [人形多机协调](../concepts/humanoid-multi-robot-coordination.md)；因联赛规则、机体尺寸与对手强度不同，不把真机冠军表现与仿真 swarm 数值直接横比。

## 结论

**ARTEMIS 证明：成人尺寸真机联赛冠军仍然依赖「强感知 + 中层避障 + 集中战术」全栈，单机 RL 射门只是可嵌入模块。**

1. **战术层正交于技能层** — behavior planner 决定角色/位姿/是否踢；Kick Manager 才调用踢球原语。
2. **队友与对手必须进状态** — 检测管道与 cf-MPC 移动障碍，是相对纯射门 RL 的核心增量。
3. **通信不是本文卖点** — 主要靠机载视觉互见；极限低带宽另见 SPL 拍卖路线。
4. **选型读法** — 要赢真机 Adult-Size 对抗 → 集中式全栈参照 ARTEMIS；要仿真快角色重分配 → [Swarm](./paper-humanoid-soccer-swarm-intelligence.md)。
5. **开源边界** — 论文引用平台仓表述含糊；入库时勿默认「可一键复现整队软件」，以项目/仓库实际链接为准。

## 局限与风险

- Paper Notebooks 深读笔记仍可能标记待补全；本页以 arXiv 群控相关章节为主编译。
- 与 RL 技能论文的成功率数字 **不可横向硬比**（规则/机体/对手不同）。
- 集中式行为逻辑在丢视、遮挡与通信失效时的降级策略需读者自行追问工程细节。

## 关联页面

- [模型预测控制](../methods/model-predictive-control.md) — 延伸阅读，了解滚动时域决策。
- [人形多机协调](../concepts/humanoid-multi-robot-coordination.md) — 集中 vs 去中心化总览
- [Swarm Intelligence 人形足球](paper-humanoid-soccer-swarm-intelligence.md) — 去中心化对照
- [Humanoid Soccer](../tasks/humanoid-soccer.md)
- [paper-notebook-category-05-locomotion](../overview/paper-notebook-category-05-locomotion.md)
- [RAVEN：RL 自适应可见图 + cf-MPC](./paper-raven-rl-adaptive-visibility-graph-mpc.md) — 同实验室在 **DAVG+cf-MPC** 上用 RL 调节障碍膨胀，专攻延迟与跟踪误差下的人形导航

## 参考来源

- [artemis_humanoid_soccer_team_coordination_arxiv_2512_09431.md](../../sources/papers/artemis_humanoid_soccer_team_coordination_arxiv_2512_09431.md)
- [humanoid_pnb_a-hierarchical-model-based-system-for-high-perfo.md](../../sources/papers/humanoid_pnb_a-hierarchical-model-based-system-for-high-perfo.md)
- 论文：<https://arxiv.org/abs/2512.09431>

## 推荐继续阅读

- Wang, Q., et al. (2025). arXiv:2512.09431.
- Nadiri, F., & Rad, A. B. (2025). *Swarm Intelligence for Collaborative Play in Humanoid Soccer Teams*. Sensors. <https://doi.org/10.3390/s25113496>
- [Robot Learning Paper Notebooks · PROGRESS.md](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)
- Hou et al., *RAVEN* ([arXiv:2607.15701](https://arxiv.org/abs/2607.15701)) — DAVG-cfMPC 导航骨干的强化学习几何自适应
