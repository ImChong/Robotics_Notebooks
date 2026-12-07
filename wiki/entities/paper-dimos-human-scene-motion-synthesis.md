---

type: entity
tags: [paper, human-scene-interaction, character-animation, reinforcement-learning, motion-synthesis, iccv2023, eth, google]
status: complete
original: ../../sources/papers/dimos_arxiv_2305_12411.md
updated: 2026-12-07
arxiv: "2305.12411"
venue: "2023 · ICCV"
code: https://github.com/zkf1997/DIMOS
related:
  - ../concepts/character-animation-vs-robotics.md
  - ../methods/diffusion-motion-generation.md
  - ../methods/crisp-real2sim.md
  - ../methods/reinforcement-learning.md
  - ./paper-amp-survey-15-physhsi.md
  - ./paper-coins-compositional-human-scene-interaction.md
  - ../overview/paper-notebook-category-14-human-motion.md
sources:
  - ../../sources/papers/dimos_arxiv_2305_12411.md
  - ../../sources/sites/dimos-zkf1997-github-io.md
  - ../../sources/repos/dimos.md
summary: "DIMOS（ICCV 2023）：RL 在 CVAE 运动基元潜空间上学习场景感知导航与 marker 引导的坐/躺/站起，无需人体–场景配对监督，可组合长程室内活动序列。"
---

# DIMOS：室内 3D 场景中的多样人体运动合成

**DIMOS**（*Synthesizing Diverse Human Motions in 3D Indoor Scenes*，arXiv:2305.12411，ICCV 2023，[项目页](https://zkf1997.github.io/DIMOS/)，[代码](https://github.com/zkf1997/DIMOS)）提出 **强化学习驱动的 human-scene interaction 合成框架**：虚拟人体在复杂室内环境中 **自主导航、与家具交互（坐/躺/站起）并串联多段活动**，而**不依赖**昂贵且难覆盖的「人体运动–3D 场景」配对采集数据。

## 一句话定义

DIMOS 提出面向 3D 场景的交互式人体运动合成框架，将高层场景语义与物理接触约束结合，生成自然且无穿模的全身交互动作。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略的范式 |
| CVAE | Conditional Variational Autoencoder | 条件变分自编码器，此处生成短时运动基元 |
| SDF | Signed Distance Field | 有符号距离场，编码点到物体表面的距离与法向梯度 |
| SMPL-X | Skinned Multi-Person Linear Model with eXpressions | 带手/脸的参数化人体网格模型 |
| MDP | Markov Decision Process | 状态–动作–奖励–转移的标准序贯决策建模框架 |
| PPO | Proximal Policy Optimization | 常用 on-policy 策略梯度 RL 算法 |
| MoCap | Motion Capture | 动作捕捉，AMASS/SAMP 等训练数据来源 |
| OOD | Out-of-Distribution | 分布外物体形状/场景，泛化评测关注点 |

## 为什么重要

- **突破配对数据瓶颈：** 传统 HSI 合成（如 SAMP 类）需要同步采集人体与场景；DIMOS 把 **目标写成奖励、感知写成状态、生成模型潜变量写成动作**，用 AMASS/SAMP 上学到的 **运动基元** + 合成场景 RL 泛化到未见家具与布局。
- **衔接 locomotion 与交互：** 继承 **GAMMA** 的高保真 waypoint 行走，又补上 **坐/躺/站起** 与 **碰撞避免**——解决 GAMMA「只会走、常穿模」与 SAMP「会坐但脚滑、多样性差」的分裂。
- **可组合的活动序列：** NavMesh 路点 + 模块化策略切换，可合成「走向 A 椅坐下 → 换 B 椅 → 躺沙发」等 **长程日常行为**，服务 AR/VR、游戏与 **具身学习训练数据** 规模化。
- **与机器人知识库的接口：** 同属「**生成式运动先验 + RL 任务策略**」家族，但与 [PhysHSI](./paper-amp-survey-15-physhsi.md) 等 **物理仿真人形** 不同，DIMOS 是 **运动学 SMPL-X 角色动画**；落地真机需经 [Motion Retargeting](../concepts/motion-retargeting.md) 与接触动力学重建模（参见 [角色动画 vs 机器人控制](../concepts/character-animation-vs-robotics.md)）。

## 流程总览

```mermaid
flowchart TB
  subgraph goals [目标与路点]
    sem["交互语义 action-object"]
    coins["COINS 静态交互生成<br/>→ marker 目标 g_m"]
    nav["NavMesh + A*<br/>→ 骨盆路点 g_p"]
    sem --> coins
  end
  subgraph ctrl [RL 策略层]
    mp["CVAE 运动基元<br/>潜变量 z = action"]
    loco["Locomotion policy<br/>可走性图 + 骨盆目标"]
    inter["Interaction policy<br/>SDF 邻近 + marker 目标"]
    mp --> loco
    mp --> inter
  end
  subgraph scene [3D 室内场景]
    mesh["家具 / 可走区域"]
  end
  nav --> loco
  coins --> inter
  mesh --> loco
  mesh --> inter
  loco -->|"到达路点"| inter
  inter -->|"站起"| loco
```

## 核心机制（归纳）

### 1）运动表示与基元

- 人体用 **SMPL-X**；运动序列用 **67 个体表 marker**（SSM2 布局，相对首帧骨盆坐标系）。
- **CVAE 运动基元**（延续 GAMMA）：给定 1–2 帧历史，解码 **0.25 s** marker 未来 → MLP 回归 SMPL-X 参数；在 **AMASS（BABEL sit/lie 子集）+ SAMP** 上训练，覆盖坐/躺技能。
- **RL 动作空间 = 基元潜变量 z**；策略输出高斯分布，PPO + KL 正则保持自然性。

### 2）场景感知 locomotion

- **状态：** marker 历史 + **局部 16×16 可走性二值图**（人体坐标系 1.6 m×1.6 m）+ 各 marker 指向目标骨盆的归一化方向。
- **奖励：** 骨盆距离/朝向 + 脚–地接触（抑脚滑）+ **bbox 与不可走格重叠惩罚**。
- **训练：** ShapeNet 随机 clutter 场景，NavMesh 采样起终点。

### 3）细粒度物体交互

- **目标：** [COINS](./paper-coins-compositional-human-scene-interaction.md) 由「action-object」语义生成 **静态交互 marker 目标**。
- **状态：** 当前 marker + 到目标的距离/方向 + **物体 SDF 值与梯度**（每人–物邻近）。
- **奖励：** marker 距离 + 顶点穿透惩罚（负 SDF）+ 脚接触项。
- **双向训练：** 随机交换初始/目标姿态，同时学 **坐下/躺下** 与 **站起**，便于回到 locomotion。

### 4）推理：树采样

测试时沿 GAMMA 做法，每步采样多个潜动作，用训练同款奖励保留 **top-K** 分支，提升目标到达与交互质量。

## 对比

| 基线或方案 | 关键差异 | 观察与限制 |
|---|---|---|
| GAMMA | 以运动基元完成 waypoint 导航，但缺少 DIMOS 的场景感知交互编排 | DIMOS 在室内家具周围的穿透与交互合理性上有改进 |
| SAMP | 依赖配对的人体运动–场景数据 | DIMOS 用 CVAE 运动基元和场景奖励学习，减少配对数据依赖 |
| DIMOS | 将导航、坐卧及起身策略串联，结合 NavMesh/A* 与局部场景表示 | 仍属于运动学合成；家具穿透和不自然躺姿未完全解决 |

上述为论文中的任务和定性评测对照，不等于真实机器人动力学验证；参见 [论文](https://arxiv.org/abs/2305.12411) 与 [原文归档](../../sources/papers/dimos_arxiv_2305_12411.md)。


## 结论

**DIMOS 的取舍是「用 RL 在运动基元潜空间里补上场景感知与物体交互，换掉人体–场景配对采集」，代价是整套方法停留在运动学层面。**

- 真正起作用的是三处改写：**目标写成奖励、感知写成状态**（局部可走性图 / 物体 SDF 值与梯度）、**CVAE 运动基元潜变量当动作**，再用 PPO + KL 正则保住运动自然度。
- 交互策略的 **双向训练**（随机交换初始/目标姿态）同时学会坐/躺与站起，是长程序列能在 locomotion 与 interaction 之间来回切换的前提；推理端的树采样只是质量增益，不是能力来源。
- 主要局限是运动学范式本身：**人–场景穿透仍存在**，躺姿数据不足；这类问题不会随奖励调参消失。
- 「不需要任何场景数据」不成立 — interaction 策略训练仍用 **PROX 静态交互 retarget 到 ShapeNet**，marker 目标来自 [COINS](./paper-coins-compositional-human-scene-interaction.md)。
- 与 [PhysHSI](./paper-amp-survey-15-physhsi.md) 任务重叠但 **平台与物理层级不同**；输出是 SMPL-X marker 轨迹，上机器人需重定向与接触/平衡约束，与 [CRISP](../methods/crisp-real2sim.md) 构成互补的上下游而非竞争。

## 源码运行时序图

入口：串联演示 `python synthesize/demo_loco_inter.py`（纯导航 `python synthesize/demo_locomotion.py`、纯交互 `python synthesize/demo_interaction.py`、交替长程 `python synthesize/demo_chain.py`）；可视化回放 `python vis_gen.py --seq_path 'results/.../results_ssm2_67_condi_marker_*.pkl'`；策略训练 `python exp_GAMMAPrimitive/train_GAMMAPolicy_collision.py` 与 `python exp_GAMMAPrimitive/train_GAMMAPolicy_marker.py`。

```mermaid
sequenceDiagram
  autonumber
  participant Demo as synthesize/demo_loco_inter.py
  participant Nav as test_navmesh.py
  participant Loco as synthesize/gen_locomotion_unify.py
  participant Inter as synthesize/gen_interaction_unify.py
  participant Env as environments.py BatchGenerator
  participant Core as GAMMAPrimitiveComboGenOP / GAMMAPolicy
  participant Vis as vis_gen.py

  Demo->>Nav: 读取 room.ply 与目标 goal.pkl，调用 create_navmesh 与 path_find 规划路点 wpath
  Demo->>Loco: 保存 waypoints/*.pkl 并启动导航生成
  Loco->>Env: BatchGeneratorSceneTest.next_body 加载 navmesh、wpath 与初始 SMPL-X 姿态
  loop expand_tree 树搜索步进至目标路点
    Loco->>Core: gen_motion_one_step 调用 generate_ppo 与 GAMMAPolicy 采样潜变量并解码 marker
    Core-->>Loco: 返回预测 marker、MoshRegressor 回归的 SMPL-X 参数与潜动作
    Loco->>Loco: SMPLXParser 重投影并按 get_map 可走性图与 get_rewards 筛选分支
  end
  Loco-->>Demo: 写入 results/locomotion/.../results_ssm2_67_condi_marker_map_0.pkl
  Demo->>Inter: 传入 last_motion_path 与 target_body_path 启动交互生成
  Inter->>Env: BatchGeneratorInteractionTest.next_body 加载或经 mesh_to_sdf 生成物体 SDF 网格
  loop expand_tree 交互树搜索
    Inter->>Core: get_feature 计算目标距离与 calc_sdf 梯度，调用 generate_ppo 合成坐起动作
    Core-->>Inter: 返回候选基元并按穿模 SDF、VPoser 与足地接触奖励排序
  end
  Inter-->>Vis: 写入 results_ssm2_67_condi_marker_inter_0.pkl 交 smplx 与 pyrender 渲染
```

图依据：`zkf1997/DIMOS@9b1b077`（2026-12-07 核对），通读 `README.md`、`test_navmesh.py`、`synthesize/demo_locomotion.py`、`synthesize/demo_interaction.py`、`synthesize/demo_loco_inter.py`、`synthesize/demo_chain.py`、`synthesize/gen_locomotion_unify.py`、`synthesize/gen_interaction_unify.py`、`vis_gen.py`、`models/models_GAMMA_primitive.py`、`models/models_policy.py`、`exp_GAMMAPrimitive/utils/environments.py` 与 `exp_GAMMAPrimitive/train_GAMMAPolicy_collision.py`、`exp_GAMMAPrimitive/train_GAMMAPolicy_marker.py`；未下载外部 Google Drive 权重与 SMPL-X 数据或运行推理与渲染。

## 工程实践

- **分层规划与接触约束**：先规划场景导航与交互关键帧，再通过物理/几何约束优化局部肢体接触，降低长时程合成中的脚滑与穿模。

## 常见误区与局限

1. **DIMOS = 物理仿真角色：** 方法是 **运动学** 的，项目页承认仍有人–场景穿透；不等于 Isaac/MuJoCo 里的动力学人形控制。
2. **不需要任何场景相关数据：** 虽不需配对轨迹，但 interaction 策略训练用 **PROX 静态交互 retarget 到 ShapeNet**；完全零场景先验不成立。
3. **可直接喂给人形 RL tracker：** 输出是 SMPL-X marker 轨迹，上机器人需 **重定向 + 接触/平衡约束**；与 [CRISP](../methods/crisp-real2sim.md)「先仿真就绪资产再 RL」是互补上下游。
4. **与 GAMMA 重复：** GAMMA 只做 **无碰撞意识的 waypoint 行走**；DIMOS 是其在 **室内 HSI** 上的扩展而非简单复现。

## 实验与评测

- **Locomotion：** 相对 SAMP Unity demo 与 GAMMA，在合成 clutter 场景上 **多样性、穿透、感知自然度** 更优。
- **Interaction：** 坐/躺 OOD 测试（不同椅形、朝向、初始姿态）优于 SAMP；可展示 Replica/PROX 重建场景、户外点云长椅、Shap-E 生成椅子。
- **局限：** 躺姿数据不足；运动学穿透；量化指标与消融见 [论文 PDF](https://arxiv.org/abs/2305.12411)。

## 关联页面

- **图形学 RL 谱系：** [角色动画 vs 机器人控制](../concepts/character-animation-vs-robotics.md) — DeepMimic/AMP 从仿真角色到真机的迁移语境；DIMOS 停留在 **场景填充 / 数据合成** 一侧。
- **生成式运动：** [扩散运动生成](../methods/diffusion-motion-generation.md) — 文本/地形条件扩散 vs DIMOS 的 **RL+CVAE 潜空间控制**。
- **Real2Sim：** [CRISP](../methods/crisp-real2sim.md) — 从视频恢复可仿真人–场景；DIMOS 从 **语义/路点目标正向合成** 运动。
- **人形场景交互：** [PhysHSI](./paper-amp-survey-15-physhsi.md) — AMP 驱动的 **真实人形** 搬箱/坐/躺/站起，与 DIMOS 任务重叠但 **平台与物理层级不同**。
- **Simulation-ready 重建：** [HSImul3R](./paper-hsimul3r.md) — 从 casual video **物理在环重建** 可进仿真器的 HSI，与 DIMOS 的 **RL 运动合成** 问题设定不同但同属 HSI 知识栈。
- **论文笔记索引：** [Human Motion 分类](../overview/paper-notebook-category-14-human-motion.md)

## 参考来源

- [DIMOS 论文归档（arXiv:2305.12411）](../../sources/papers/dimos_arxiv_2305_12411.md)
- [DIMOS 项目页](../../sources/sites/dimos-zkf1997-github-io.md)
- [zkf1997/DIMOS 代码索引](../../sources/repos/dimos.md)

## 推荐继续阅读

- [DIMOS 项目页](https://zkf1997.github.io/DIMOS/) — 演示视频、OOD 案例与训练演化
- [GAMMA 项目页](https://yz-cnsdq-z.github.io/) — 潜空间 locomotion 基座
- [COINS 实体页](./paper-coins-compositional-human-scene-interaction.md) — 语义可控静态人–场景交互（DIMOS 的 marker 目标来源）
- [arXiv:2305.12411](https://arxiv.org/abs/2305.12411) — 完整方法与实验
