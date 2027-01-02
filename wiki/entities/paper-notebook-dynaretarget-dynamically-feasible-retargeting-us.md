---
type: entity
tags: [paper, humanoid, motion-retargeting, loco-manipulation, trajectory-optimization, humanoid-paper-notebooks]
status: complete
updated: 2027-01-02
arxiv: "2602.06827"
related:
  - ../methods/dynaretarget-sbto-motion-retargeting.md
  - ../overview/paper-notebook-category-14-human-motion.md
  - ../overview/humanoid-paper-notebooks-index.md
  - ./sbto.md
  - ../entities/paper-hrl-stack-03-omniretarget.md
  - ../methods/spider-physics-informed-dexterous-retargeting.md
  - ../concepts/motion-retargeting-pipeline.md
  - ../tasks/loco-manipulation.md
  - ./paper-diplo-self-distilled-diffusion-planning.md
sources:
  - ../../sources/papers/dynaretarget_arxiv_2602_06827.md
  - ../../sources/papers/humanoid_pnb_dynaretarget-dynamically-feasible-retargeting-us.md
  - ../../sources/sites/dynaretarget-github-io.md
  - ../../sources/repos/sbto.md
  - ../../sources/papers/diplo-self-distilled-diffusion-planning_arxiv_2610_24847.md
original: ../../sources/papers/dynaretarget_arxiv_2602_06827.md
summary: "DynaRetarget：IK + 增量 SBTO 把运动学参考精炼为动力学可行的人形–物体轨迹，PPO 跟踪 + DR 零样本实机 loco-manipulation；OmniRetarget 285 motions 上 refinement 成功率约 77%，下游 RL 约 97%。"
authors:
  - "Victor Dhédin"
  - "Ilyass Taouil"
  - "Shafeef Omar"
  - "Dian Yu"
  - "Kun Tao"
  - "Angela Dai"
  - "Majid Khadiv"
institutions: [tum]
---

# DynaRetarget

**DynaRetarget**（*Dynamically-Feasible Retargeting using Sampling-Based Trajectory Optimization*，arXiv:[2602.06827](https://arxiv.org/abs/2602.06827)，[项目页](https://atarilab.github.io/dynaretarget.io/)）是 Atari Lab 等人提出的 **人形 loco-manipulation 重定向与部署** 管线：IK 运动学参考 → **SBTO** 动态精炼 → **PPO** 跟踪策略 + **domain randomization** → 真机零样本。算法细节见方法页 [DynaRetarget / SBTO](../methods/dynaretarget-sbto-motion-retargeting.md)；SBTO 实现见 [sbto](./sbto.md)（[GitHub](https://github.com/Atarilab/sbto)）。

本页同时索引 [Robot Learning Paper Notebooks](https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html) **14_Human_Motion** 分类条目（深读笔记待姊妹仓库撰写）。

> 署名核对（2027-01-02）：[arXiv:2602.06827v4 原文首页](https://arxiv.org/html/2602.06827v4)（[作者元数据](https://arxiv.org/abs/2602.06827v4)）。署名机构：Munich Institute of Robotics and Machine Intelligence, Technical University of Munich；Huawei-TUM joint laboratory 是支持单位，不计署名机构。按论文署名保留机构名称；不把资助、机器人平台或独立研究者作机构。

## 一句话定义

用 **增量时域采样式轨迹优化（SBTO）** 把 imperfect kinematic 人形–物体演示 refinement 为长时域动力学可行轨迹，再训 RL tracking policy 实现 contact-rich loco-manipulation 的 sim2real 零样本迁移。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SBTO | Sampling-Based Trajectory Optimization | 增量扩展优化时域的 CEM + MuJoCo rollout 精炼器 |
| SBMPC | Sampling-Based Model Predictive Control | 短视距采样 MPC；SPIDER 等对照基线 |
| IK | Inverse Kinematics | 运动学前端，产出待精炼参考 |
| DR | Domain Randomization | RL 训练随机化以提升 sim2real |
| PPO | Proximal Policy Optimization | 下游 tracking 策略算法 |
| G1 | Unitree G1 Humanoid | 论文主实验与真机平台 |

## 为什么重要

- **填补 kinematic → dynamic 缺口：** [OmniRetarget](./paper-hrl-stack-03-omniretarget.md) 等 interaction-preserving **运动学** 参考在 loco-manipulation 上仍可能有缺失接触与穿透；DynaRetarget 在同一 tracking objective 下做 **physics-consistent refinement**。
- **长时域优于 SBMPC：** 相对 [SPIDER](../methods/spider-physics-informed-dexterous-retargeting.md) 的 SBMPC，SBTO 在 **285** 条 OmniRetarget G1–box motion 上成功率 **76.8% vs 37.9%**，轨迹更平滑。
- **下游 RL 与真机：** 精炼参考使 PPO tracking 成功率 **97.09%**（vs kinematic **79.41%**），样本效率更高；真机展示踢、搬、推、手递等 **contact-rich** 行为（Fig. 1）。
- **演示增广：** 单条参考可 refine 到不同 **质量/尺寸/几何**（box、cylinder、chair、shelf），利于 synthetic loco-manipulation 数据集扩展；后续 [DiPLO](./paper-diplo-self-distilled-diffusion-planning.md)（arXiv:2610.24847v1）直接基于 SBTO 对 29 段 OmniRetarget 示范做动力学精炼与对称增广（扩至 7,184 条可行轨迹），用于预训练与自蒸馏扩散搬运规划。

## 核心原理与方法概要

| 模块 | 作用 |
|------|------|
| IK retargeting | 人–物体演示 → 运动学 robot–object 参考 |
| **SBTO** | CEM 采样 PD knot；增量 horizon + warm-start；可选 **SBTO_skip** 前缀缓存 |
| RL tracking | PPO + residual action；body/object/contact rewards；mjlab 8192 envs |
| Sim2Real | 物体位姿/速度/摩擦/外力 DR；无 object-tracking 早停 |

### 流程总览

```mermaid
flowchart TB
  subgraph demo["人类演示"]
    mocap["人–物体 MoCap / 已有 kinematic 库"]
  end
  subgraph retarget["DynaRetarget"]
    ik["IK 运动学重定向"]
    sbto["SBTO 动态精炼<br/>MuJoCo + CEM"]
    mocap --> ik --> sbto
  end
  subgraph rl["下游 RL"]
    track["PPO tracking + contact match"]
    dr["Domain randomization"]
    sbto --> track --> dr
  end
  subgraph real["真机 G1"]
    tasks["踢 · 搬 · 推 · 手递"]
    dr --> tasks
  end
```

## 源码运行时序图

官方仓库 [Atarilab/sbto](https://github.com/Atarilab/sbto)（README 自称 SBTO 官方实现，`pyproject.toml` 声明 MIT 但仓根无 LICENSE 文件，2026-11-05 HEAD `cbed4ed`）只覆盖管线中的 **SBTO 精炼阶段**：输入是 OmniRetarget 数据集（`robot-object.zip`）里已有的运动学参考，仓内没有 IK 前端，也没有 PPO tracking / sim2real 训练代码（读自 README 与 `sbto/main.py`、`sbto/run/optimize.py`、`sbto/utils/hydra.py`，未运行）。默认配置 `warm_start: incremental`、`solver: cem`、`task: g1/robot_object_ref`：

```mermaid
sequenceDiagram
    autonumber
    actor U as 使用者
    participant M as sbto/main.py (Hydra)
    participant I as instantiate_from_cfg
    participant O as optimize_incremental_opt
    participant S as CEM solver
    participant R as MuJoCo rollout + task cost
    participant D as save_results
    U->>M: python3 sbto/main.py task.cfg_ref.motion_path=OmniRetarget npz
    M->>I: 构造 sim / task(带参考) / solver
    M->>M: 用参考关节轨迹初始化 PD knots 均值
    M->>O: optimize_and_save_data
    loop N_knots 从 2 增至全部
        O->>S: 只优化前 N 个 knot 的维度
        loop 直到增量 std 低于阈值或达到迭代上限
            S->>R: get_samples 采样后经 MuJoCo rollout，按任务代价评估
            R-->>S: 各样本代价
            S->>S: update 采样分布
        end
    end
    O->>D: 保存最优 knots、代价与可视化
    D-->>U: 动力学可行的机器人-物体轨迹
```

复现路径：下载 OmniRetarget `robot-object` 数据 → `sbto/main.py` 精炼 → 用 `scripts/visualize_traj.py` 回放；换物体质量/尺寸/几何靠 Hydra 的 `mj_scene` 覆盖。论文下游的 PPO + domain randomization 与真机部署代码未随该仓发布。

## 工程实践与局限

- **工程复现边界**：`Atarilab/sbto` 仅包含 SBTO 动力学精炼阶段（输入 OmniRetarget `robot-object.zip`），不含 IK 前端与下游 PPO+DR 训练及真机部署栈。
- **计算与物理局限**：`SBTO_skip` 约需 20 s / 1 s 运动（112 核 CPU），且精炼效果受 MuJoCo 接触模型与初始运动学参考质量约束。

## 实验与评测

- **Refinement（OmniRetarget 285 motions）：** SBTO_skip **76.8%** success；SPIDER **37.9%**；物体 pos/rot 误差显著更低（Table III）。成功判据为物体平均位置误差 <10 cm 且旋转误差 <25°。
- **下游跟踪误差（Table V）：** 用 SBTO 参考时物体位置误差 8.81±1.16 cm、朝向误差 0.11±0.02 rad；用 OmniRetarget 运动学参考为 12.50±6.70 cm、0.18±0.09 rad。
- **下游 RL（8 motions · 1024 episodes）：** DynaRetarget **97.09%** vs OmniRetarget kinematic **79.41%** object tracking success（Table V）。
- **增广：** box 质量 **0.1–8 kg**、边长 **0.2–0.4 m**；chair / shelf mesh 亦可 refine。
- **计算：** SBTO_skip 约 **20 s / 1 s** motion（112-core CPU）；相对 SPIDER 仿真步约 **0.96×**。

## 结论

**IK + 增量 SBTO 在同一 tracking objective 下做 physics-consistent refinement，填补 kinematic→dynamic 缺口，PPO+DR 零样本上真机 loco-manipulation。**

1. **长时域优于 SBMPC** — OmniRetarget 285 条 G1–box motion 上 SBTO_skip 成功率 76.8% vs SPIDER 37.9%，轨迹更平滑。
2. **下游 RL 增益** — 精炼参考使 PPO tracking object 成功率 97.09%，对比 OmniRetarget kinematic 79.41%。
3. **演示增广** — 单条参考可 refine 到不同质量/尺寸/几何（box 质量 0.1–8 kg、边长 0.2–0.4 m，chair / shelf mesh）。
4. **计算成本** — SBTO_skip 约 20 s / 1 s motion（112-core CPU），相对 SPIDER 仿真步约 0.96×。
5. **真机与状态** — 展示踢/搬/推/手递等 contact-rich 行为；本页为 Paper Notebooks 14_Human_Motion 索引，深读笔记待撰写。

## 与其他工作对比

| 方法 | 精炼方式 | 长时域 | OmniRetarget 285 | 开源 |
|------|----------|--------|------------------|------|
| OmniRetarget | 仅 kinematic SOCP | — | 作为输入参考 | holosoma |
| SPIDER | SBMPC 短 horizon | 弱 | **37.9%** | 站点 |
| **DynaRetarget** | **SBTO 增量 full-horizon** | **强** | **76.8%** | **[sbto](https://github.com/Atarilab/sbto)** |

## 核心信息

| 字段 | 内容 |
|------|------|
| 分类 | Paper Notebooks **14_Human_Motion** |
| 深读状态 | 待撰写（[PROGRESS.md](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)） |
| 链接 | [项目页](https://atarilab.github.io/dynaretarget.io/) · [arXiv](https://arxiv.org/abs/2602.06827) · [SBTO 代码](https://github.com/Atarilab/sbto) · [项目页源码](https://github.com/Atarilab/dynaretarget.io) |

## 与其他页面的关系

- 方法细节：[dynaretarget-sbto-motion-retargeting.md](../methods/dynaretarget-sbto-motion-retargeting.md)
- 代码实体：[sbto](./sbto.md)
- Kinematic 上游：[OmniRetarget](./paper-hrl-stack-03-omniretarget.md)、[OmniRetarget 数据集](./omniretarget-dataset.md)
- 采样 refinement 对照：[SPIDER](../methods/spider-physics-informed-dexterous-retargeting.md)
- 流水线定位：[Motion Retargeting Pipeline](../concepts/motion-retargeting-pipeline.md)
- 同团队相关：[MotionDisco](./paper-motiondisco-extreme-humanoid-loco-manipulation.md)、[DiPLO（SBTO 下游自蒸馏扩散规划）](./paper-diplo-self-distilled-diffusion-planning.md)
- 分类父节点：[paper-notebook-category-14-human-motion](../overview/paper-notebook-category-14-human-motion.md)

## 关联页面

- [DynaRetarget / SBTO 方法页](../methods/dynaretarget-sbto-motion-retargeting.md)
- [OmniRetarget](./paper-hrl-stack-03-omniretarget.md) · [DiPLO](./paper-diplo-self-distilled-diffusion-planning.md)
- [Loco-Manipulation](../tasks/loco-manipulation.md) · [Motion Retargeting Pipeline](../concepts/motion-retargeting-pipeline.md)

## 参考来源

- [dynaretarget_arxiv_2602_06827.md](../../sources/papers/dynaretarget_arxiv_2602_06827.md) — 论文主归档
- [humanoid_pnb_dynaretarget-dynamically-feasible-retargeting-us.md](../../sources/papers/humanoid_pnb_dynaretarget-dynamically-feasible-retargeting-us.md) — Paper Notebooks 进度锚点
- [dynaretarget-github-io.md](../../sources/sites/dynaretarget-github-io.md) — 项目页
- [sbto.md](../../sources/repos/sbto.md) — SBTO 官方实现
- [diplo-self-distilled-diffusion-planning_arxiv_2610_24847.md](../../sources/papers/diplo-self-distilled-diffusion-planning_arxiv_2610_24847.md) — DiPLO 下游应用 SBTO 精炼数据归档（2026-11-18）

## 推荐继续阅读

- arXiv：<https://arxiv.org/abs/2602.06827>
- 项目页：<https://atarilab.github.io/dynaretarget.io/>
- SBTO：<https://github.com/Atarilab/sbto>
- OmniRetarget 数据：<https://huggingface.co/datasets/omniretarget/OmniRetarget_Dataset>
