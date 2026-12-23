---
type: entity
tags: [paper, humanoid, rl, motion-retargeting, motion-control, interaction-mesh, loco-manipulation, data-generation, amazon-far, body-system-stack, icra-2026]
status: complete
updated: 2026-12-11
arxiv: "2509.26633"
venue: ICRA 2026
summary: "OmniRetarget 用 interaction mesh + Sequential SOCP 硬约束生成交互保留的人形运动学参考，支持单演示增广与 holosoma 开源管线；下游 5 reward + 4 DR 无 curriculum 即可 G1 零样本实机 30 s parkour/loco-manipulation；PHP 等论文的原子技能重定向上游。"
related:
  - ../overview/humanoid-motion-cerebellum-technology-map.md
  - ../overview/motion-cerebellum-category-03-data-pipeline.md
  - ../overview/humanoid-rl-motion-control-body-system-stack.md
  - ../overview/humanoid-amp-motion-prior-survey.md
  - ./paper-hrl-stack-22-perceptive-humanoid-parkour.md
  - ./holosoma.md
  - ./paper-notebook-dynaretarget-dynamically-feasible-retargeting-us.md
  - ../methods/dynaretarget-sbto-motion-retargeting.md
  - ./omniretarget-dataset.md
  - ../concepts/motion-retargeting.md
  - ../methods/motion-retargeting-gmr.md
  - ../tasks/loco-manipulation.md
  - ./unitree-g1.md
  - ./paper-egohtr.md
  - ./paper-umr-unified-motion-retargeting.md
  - ./paper-hoi-retarget.md
original:
  - ../../sources/papers/omniretarget_reading_arxiv_2509_26633_or3.md
sources:
  - ../../sources/papers/omniretarget_arxiv_2509_26633.md
  - ../../sources/sites/omniretarget-github-io.md
  - ../../sources/repos/holosoma.md
  - ../../sources/sites/omniretarget-dataset-huggingface.md
  - ../../sources/papers/humanoid_rl_stack_03_omniretarget_interaction_preserving_data_generat.md
  - ../../sources/papers/humanoid_rl_stack_42_catalog.md
  - ../../sources/papers/motion_cerebellum_64_catalog.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_motion_cerebellum_survey.md
  - ../../sources/papers/egohtr_arxiv_2607_13472.md
---

# OmniRetarget

**OmniRetarget**（*OmniRetarget: Interaction-Preserving Data Generation for Humanoid Whole-Body Loco-Manipulation and Scene Interaction*，ICRA 2026，arXiv:[2509.26633](https://arxiv.org/abs/2509.26633)，[项目页](https://omniretarget.github.io/)）是 Amazon FAR 团队的**交互保留人形运动重定向与数据生成**引擎：用 **interaction mesh** 显式建模人/机器人与物体、地形之间的空间关系，在**硬运动学约束**下最小化 Laplacian 形变能，生成可下游 RL 跟踪的高质量参考，并能把**单条人类演示**增广到多种 embodiment、地形与物体配置。代码与训练管线以 **[holosoma](./holosoma.md)** 开源；公开重定向轨迹见 **[OmniRetarget 数据集](./omniretarget-dataset.md)**。

本页在 [42 篇 humanoid RL 身体系统栈](../overview/humanoid-rl-motion-control-body-system-stack.md) 中编号 **03/42**（**01 数据 · 重定向 · 遥操作**）。下游应用示例：[Perceptive Humanoid Parkour（PHP）](./paper-hrl-stack-22-perceptive-humanoid-parkour.md) 用其构建跑酷**原子技能库**。

## 一句话定义

OmniRetarget 是用 interaction mesh（Laplacian 形变能最小化）加硬运动学约束、逐帧 Sequential SOCP 求解的人形交互保留重定向与数据增广引擎，产出的参考让极简 RL（5 reward + 4 DR）即可零样本上真机。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SOCP | Second-Order Cone Program | 二阶锥规划；OmniRetarget 逐帧序列求解器 |
| SDF | Signed Distance Function | 有符号距离场；用于硬非穿透约束 |
| WBT | Whole-Body Tracking | 全身参考轨迹跟踪类 RL 任务 |
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略的范式 |
| GMR | General Motion Retargeting | 把人体/视频动作重定向为机器人可执行参考 |
| DR | Domain Randomization | 训练时随机化仿真参数以提升跨域鲁棒迁移 |
| G1 | Unitree G1 Humanoid | 宇树入门级教育科研人形平台 |
| MoCap | Motion Capture | 动作捕捉，参考动作与演示数据的主要来源 |

## 为什么重要

- 在 [运动小脑 64 篇技术地图](../overview/humanoid-motion-cerebellum-technology-map.md) 中归类为 **C 数据入口**（20/64）：重定向：交互关系保持的数据生成。
- **关键词是 interaction-preserving：** 不仅匹配关键点，而是保留 agent–object–terrain 的相对几何与接触关系，缓解传统 PHC/GMR 的穿透、脚滑与「场景盲」。
- **硬约束 + 可增广：** Sequential SOCP 每帧求解；固定源 mesh、变化目标场景即可批量生成新轨迹——论文报告 **8+ 小时**、项目页 **9+ 小时** 重定向，kinematic 指标优于 PHC/GMR/VideoMimic。
- **极简下游 RL：** 与 BeyondMimic 叙事一致，**5 项 reward + 4 项 DR**、**无 curriculum** 即可在 G1 上零样本实机长时程 parkour / loco-manipulation（最长约 **30 s**）。
- **工程闭环：** [holosoma](./holosoma.md) 统一重定向、WBT 训练与 sim-to-real；HF 数据集提供 **4.0 h** 可直接加载的 G1 轨迹。

## 方法

| 模块 | 作用 |
|------|------|
| Interaction mesh | 关键关节 + 物体/环境采样点 **Delaunay 四面体**；最小化源/目标 **Laplacian 坐标差** |
| 硬约束 | SDF **非穿透**、关节/速度界、stance 脚 **位置固定**（源 xy 速度 <1 cm/s） |
| 求解 | **Sequential SOCP**；Drake 处理四元数浮动基在 $\mathbb{S}^3$ 上的导数 |
| 增广 | 物体位姿/形状、地形高度；物体**局部系**建 mesh；下身锚定 nominal 防刚体漂移 |
| Embodiment | G1 / H1 / Booster T1 — 仅改关键点对应与碰撞模型 |
| 下游 RL | DeepMimic 式 body/object tracking + action rate + 软限位 + 自碰；BeyondMimic 超参开箱即用 |

### 流程总览

```mermaid
flowchart TB
  subgraph in [人类演示]
    mocap["MoCap\nOMOMO · LAFAN1 · 自采"]
  end
  subgraph retarget [OmniRetarget · holosoma_retargeting]
    mesh["Delaunay interaction mesh"]
    socp["逐帧 Sequential SOCP\nLaplacian 最小 + 硬约束"]
    aug["增广：物体位姿/形状 · 地形高度 · embodiment"]
    mocap --> mesh --> socp --> aug
  end
  subgraph data [数据产物]
    traj["运动学参考轨迹\n8–9+ h 论文规模 · 4 h HF 公开"]
    aug --> traj
  end
  subgraph rl [下游 RL · holosoma]
    obs["最小本体感知\n参考位/速 + 本体 + 上步动作"]
    rew["5 reward · 4 DR · 无 curriculum"]
    pol["WBT 策略"]
    traj --> obs --> rew --> pol
  end
  subgraph real [真机 G1]
    demo["搬运 · 攀台 · 爬行 · 30 s 跑酷序列 · 墙翻"]
    pol --> demo
  end
```

## 下游 RL 配方（论文 §IV）

**观测：** 参考关节位/速、骨盆位姿误差；本体骨盆线/角速度、关节位/速；上一步动作（敏捷动作可 mask 骨盆线位置/速度）。

**5 项 reward：** body tracking（DeepMimic 位姿/速度）、object tracking（适用时）、action rate、soft joint limit、self-collision（接触力 >1 N 二值惩罚）。

**4 项机器人 DR：** 躯干 COM 扰动、关节默认位、随机推、观测噪声；物体侧随机化质量/COM/惯量/形状。

## 源码运行时序图

官方代码以 [holosoma](https://github.com/amazon-far/holosoma) 发布，拆为三个顶层包：`holosoma_retargeting`（OmniRetarget 重定向引擎）、`holosoma`（RL 训练）、`holosoma_inference`（sim2sim / sim2real 推理部署），共享 WandB 实验管理。`demo_scripts/demo_omomo_wb_tracking.sh` 等脚本可端到端跑通「重定向 → WBT 训练」；一次完整运行的模块交互如下（命令细节见 [sources/repos/holosoma.md](../../sources/repos/holosoma.md)）：

```mermaid
sequenceDiagram
    autonumber
    actor U as 用户
    participant RT as holosoma_retargeting<br/>OmniRetarget 引擎
    participant TR as holosoma<br/>train_agent.py
    participant SIM as 仿真器<br/>IsaacGym / IsaacSim / MJWarp
    participant WB as WandB
    participant INF as holosoma_inference
    U->>RT: demo_omomo_wb_tracking.sh<br/>输入 MoCap（OMOMO / LAFAN1 / 自采）
    RT->>RT: interaction mesh + Sequential SOCP<br/>硬约束求解 + 物体/地形/embodiment 增广
    RT-->>TR: 运动学参考轨迹
    U->>TR: train_agent.py exp:g1-29dof-…<br/>simulator:isaacgym logger:wandb
    TR->>SIM: 创建并行环境（G1 / T1）<br/>加载参考轨迹
    loop RL 迭代（PPO / FastSAC）
        TR->>SIM: 批量动作
        SIM-->>TR: 观测 + 5 reward<br/>（4 DR · 无 curriculum）
        TR->>WB: 曲线 / 视频 / ONNX checkpoint
    end
    U->>INF: 部署（sim2sim / sim2real）
    INF->>WB: 拉取 checkpoint / ONNX
    INF-->>U: MuJoCo 验证 → G1 真机 WBT
```

- **重定向与训练解耦**：`holosoma_retargeting` 产出的参考轨迹是纯运动学数据资产（HF 公开 4 h），可独立于 RL 复用；LAFAN1 因许可需用该包自行重定向。
- **checkpoint 全托管 WandB**：训练自动上传 ONNX，推理端直接按运行号拉取，三包之间不靠本地文件路径耦合。

## 实验与评测

- **数据规模：** OMOMO、LAFAN1、自采 MoCap → 论文 **8+ h**；HF 公开 **4.0 h**（OMOMO + 自采；LAFAN1 需自行重定向）。
- **Kinematic（Table II · OMOMO 物体）：** 相对 PHC/GMR，**穿透时长/深度、脚滑、接触保留**与下游 **RL 成功率**更优（PHC 成功率约 71%，GMR 约 51%）。
- **增广：** 全增广集评估成功率 **79.1%** vs nominal **82.2%**；纯 DR 扰动物体效果差于 kinematic 增广。
- **旗舰真机：** 4.6 kg 椅子搬运 → 0.9 m 攀台 → 跳下翻滚（**30 s**）；墙翻峰值角速度 **15 rad/s**。

## 结论

**交互保留的硬约束重定向比更炫的下游 RL 配方更决定成功率；kinematic 增广优于纯物体 DR，公开数据与论文规模要分开读。**

1. **Interaction mesh + Sequential SOCP 硬约束是主杠杆** — SDF 非穿透、关节/速度界、stance 脚固定，相对 PHC/GMR 在穿透、脚滑、接触保留上更优，并抬高下游 RL 成功率（PHC 约 **71%**，GMR 约 **51%**）。
2. **下游 RL 刻意极简仍能上真机** — DeepMimic 式 **5 reward + 4 DR、无 curriculum**，BeyondMimic 超参开箱即可；瓶颈在参考质量而非复杂课程。
3. **kinematic 增广优于纯 DR** — 全增广集成功率 **79.1%** vs nominal **82.2%**（略降可接受）；纯 DR 扰动物体效果差于 kinematic 增广。
4. **数据口径：论文 8+ h vs HF 公开 4.0 h** — 公开为 OMOMO+自采；LAFAN1 因许可需用 `holosoma_retargeting` 自行重定向。
5. **真机旗舰读法** — 4.6 kg 椅搬运→0.9 m 攀台→翻滚约 **30 s**；墙翻峰值角速度 **15 rad/s**，验证交互保留轨迹可支撑高动态 WBT。
6. **重定向与训练解耦** — 运动学轨迹是可复用资产（WandB 托管 ONNX），换 embodiment 主要改关键点对应与碰撞模型。

## 与其他工作对比

| 方法 | 硬约束 | 物体/地形交互 | 数据增广 | 开源 |
|------|--------|---------------|----------|------|
| PHC / GMR | 弱/无 | 通常无 | 无 | 部分 |
| VideoMimic | 软惩罚 | 地形为主 | 无 | 部分 |
| IMMA | 有 | 无环境/物体 | 无 | 否 |
| **OmniRetarget** | 有 | 有 | 有 | **holosoma + HF 数据** |
| [OTRetarget](./paper-otretarget.md) | 有（关节/速度界 + 碰撞） | 有（**OT 表面对应 + 物体位姿联合 IK**） | 物体几何替换 | 待发布 |
| [HOI-Retarget](./paper-hoi-retarget.md) | 有（关节界） | 有（**物体系 contact**） | 物体尺度 | **GitHub + HF 6.9k clips** |

**HOI 接触精度轴：** [HOI-Retarget](./paper-hoi-retarget.md)（arXiv:2609.34674）在 OMOMO/G1 上报告 mean contact-point gap **0.5 cm** vs 本文 interaction-mesh 路线 **18.3 cm**，且约 **4.6×** 更快 — 选型时若下游 LfD 敏感于 **抓取点/薄物体**，宜优先 contact-centric 参考；若需 **地形+全身场景交互 mesh**，仍用本文 holosoma 栈。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 03/42 |
| 系统栈层 | 01 数据 · 重定向 · 遥操作 |
| 会议 | ICRA 2026 |
| 机构 | Amazon FAR；MIT；UC Berkeley；Stanford；CMU |
| 链接 | [项目页](https://omniretarget.github.io/) · [arXiv](https://arxiv.org/abs/2509.26633) · [代码](https://github.com/amazon-far/holosoma) · [数据集](https://huggingface.co/datasets/omniretarget/OmniRetarget_Dataset) |

## 与其他页面的关系

- 代码/部署：[holosoma](./holosoma.md)
- 公开轨迹：[OmniRetarget 数据集](./omniretarget-dataset.md)
- 下游跑酷：[PHP（2602.15827）](./paper-hrl-stack-22-perceptive-humanoid-parkour.md)
- Dynamic refinement：[DynaRetarget / SBTO](../methods/dynaretarget-sbto-motion-retargeting.md) 以本库 kinematic 参考为 SBTO 输入（285 motions · refinement **76.8%**）
- Dynamic refinement（多重打靶）：[Shooting for Contact / DSMS](./paper-shooting-for-contact.md) — 论文 Table II 以 OmniRetarget 为运动学基线对照（super-hero backflip 落地 9.3% vs DSMS 98.7%）
- 下游数据消费：[EgoHTR](./paper-egohtr.md) 项目页声明 Human2Robot 场景感知 retarget 基于 OmniRetarget / GMR / CoACD
- 表面对应对照：[UMR](./paper-umr-unified-motion-retargeting.md) — 点云接触向量、无粘脚硬约束；Carry/Kick/Stair 报告优于本文，Chair 上本文略好
- 终端运输距离变体：[DCRR（2609.21467）](./paper-dcrr-distance-conditioned-humanoid-transport.md) — 在 retargeted 源参考上重拼 termination 段，构造距离条件 loco-manip 监督
- HOI 接触保真：[HOI-Retarget（2609.34674）](./paper-hoi-retarget.md) — 物体系 contact target + 窗口 NLP；vendored GMR IK；可接 DynaRetarget 作 dynamic refinement
- 机器人+物体联合重定向：[OTRetarget](./paper-otretarget.md)（2609.36602）— OMOMO 上交互 Jaccard 87% / 深度误差 8.7 mm，论文报告本文为 28% / 29.3 mm；物体轨迹随目标机器人重解，而非照搬人体演示世界坐标
- 问题域：[Motion Retargeting](../concepts/motion-retargeting.md)、[GMR](../methods/motion-retargeting-gmr.md)、[Loco-Manipulation](../tasks/loco-manipulation.md)
- 总框架：[humanoid-rl-motion-control-body-system-stack.md](../overview/humanoid-rl-motion-control-body-system-stack.md)

## 核心原理

对每帧 t，求解浮动基位姿与关节角 $q_t$，使源 mesh 与机器人 mesh 的 Laplacian 坐标差最小（$L(p_i)=p_i-\sum_j w_{ij}p_j$，均匀权重），同时加时间平滑项，并满足 SDF 非穿透、关节/速度界、stance 脚位置固定四类硬约束（论文式 3a–3e）。这样人体与物体/地形的相对几何被「拉伸而非丢弃」，而不是只匹配关键点。增广即固定源 mesh、改目标物体/地形后重解同一优化。

## 工程实践

- **解算设置（论文附录 D）：** 每帧 Sequential SOCP 至多迭代 10 次，以上一帧解热启动，信赖域半径 ε=0.2；四元数浮动基导数交给 Drake 自动微分。
- **关键点对应：** 方法对关键点位置不敏感，只需人-机语义一致（手对手）；换 G1/H1/Booster T1 只改对应与碰撞模型。
- **物体系建 mesh：** 物体旋转时 Laplacian 在世界系会变、在物体系不变，所以交互 mesh 必须在物体局部系构建；增广时再给下半身加锚定代价，避免退化成整体刚体变换。
- **数据口径：** 论文数据约 2.78 h OMOMO + 1 h 自采 + 4.6 h LAFAN1；HF 公开版口径见上文，勿混用。
- **RL 侧：** 直接沿用 BeyondMimic 权重，不调参；物体偏离 1.0 m / 45° 才终止，且仅在身体跟踪达标后启用；墙翻这类高动态动作需放宽终止阈值（0.5 m）并去掉脚朝向奖励，并要求 IMU 可测 15 rad/s 以上角速度。

## 局限

- **逐帧优化：** 约束线性化会残留小幅穿透（靠 RL 兜底），且逐帧解对视频等噪声源的鲁棒性有限；作者提出整条轨迹联合优化为后续方向。
- **纯运动学：** 不含动力学，需下游 RL 弥合；动力学精修见 DynaRetarget / DSMS 等页。
- **极简 RL 的上限：** 作者归因攀台任务中仅剩的 1 个失败动作于无 curriculum 的简单 RL 设定。
- **盲策略：** 观测不含场景/物体信息，只能严格跟踪参考，泛化靠 kinematic 增广而非 DR。
- **接触精度（推断）：** 相较 contact-centric 方法，抓取点精度较粗，见上文 HOI-Retarget 对比。

## 关联

- [CoLM](./paper-colm-humanoid.md) — 接触引导重定向、交互场与生成/跟踪监督的后续比较。
- [SIMON](./paper-simon-agentic-humanoid.md) — 编码代理借助物理验证修订参考，并考察重定向后的实际执行。

- 同族工程与数据：[holosoma](./holosoma.md)、[OmniRetarget 数据集](./omniretarget-dataset.md)
- 下游与对照：[PHP](./paper-hrl-stack-22-perceptive-humanoid-parkour.md)、[HOI-Retarget](./paper-hoi-retarget.md)、[UMR](./paper-umr-unified-motion-retargeting.md)
- 问题域：[Motion Retargeting](../concepts/motion-retargeting.md)、[Loco-Manipulation](../tasks/loco-manipulation.md)

## 参考来源

- [omniretarget_arxiv_2509_26633.md](../../sources/papers/omniretarget_arxiv_2509_26633.md) — 论文全文消化（主归档）
- [omniretarget-github-io.md](../../sources/sites/omniretarget-github-io.md) — 项目页与交互演示
- [holosoma.md](../../sources/repos/holosoma.md) — 开源代码框架
- [omniretarget-dataset-huggingface.md](../../sources/sites/omniretarget-dataset-huggingface.md) — HuggingFace 数据集
- [humanoid_rl_stack_03_omniretarget_interaction_preserving_data_generat.md](../../sources/papers/humanoid_rl_stack_03_omniretarget_interaction_preserving_data_generat.md) — 42 篇栈策展摘录
- [egohtr_arxiv_2607_13472.md](../../sources/papers/egohtr_arxiv_2607_13472.md) — EgoHTR 将本方法列为场景感知 retarget 上游

## 推荐继续阅读

- arXiv：<https://arxiv.org/abs/2509.26633>
- 项目页：<https://omniretarget.github.io/>
- 代码：<https://github.com/amazon-far/holosoma>
- 数据集：<https://huggingface.co/datasets/omniretarget/OmniRetarget_Dataset>
