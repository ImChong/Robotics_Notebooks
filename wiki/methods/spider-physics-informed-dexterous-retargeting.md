---

type: method
tags: [robotics, motion-retargeting, dexterous-manipulation, humanoid, physics-simulation, imitation-learning, contact-rich-manipulation, paper, humanoid-paper-notebooks]
status: complete
code: https://github.com/facebookresearch/spider
date: 2026-05-17
updated: 2026-11-15
venue: "2025.11"
related:
  - ../entities/paper-morphmpc.md
  - ../overview/paper-notebook-category-04-loco-manipulation-and-wbc.md
  - ../overview/humanoid-paper-notebooks-index.md
  - ../concepts/motion-retargeting.md
  - ../concepts/motion-retargeting-pipeline.md
  - ./motion-retargeting-gmr.md
  - ./neural-motion-retargeting-nmr.md
  - ./reactor-physics-aware-motion-retargeting.md
  - ./dynaretarget-sbto-motion-retargeting.md
  - ./toporetarget-interaction-preserving-dexterous-retargeting.md
  - ./regrind-retargeting-guided-rl.md
  - ../entities/paper-notebook-dynaretarget-dynamically-feasible-retargeting-us.md
  - ../entities/paper-chord-contact-wrench-dexterous-manipulation.md
  - ../entities/paper-flashdexretarget.md
  - ../entities/paper-card-contact-anchored-retargeting.md
  - ../tasks/manipulation.md
  - ./imitation-learning.md
sources:
  - ../../sources/papers/spider_scalable_physics_informed_dexterous_retargeting.md
  - ../../sources/sites/jc-bao-spider-project-github-io.md
  - ../../sources/papers/humanoid_pnb_spider.md
  - ../../sources/papers/flashdexretarget_arxiv_2610_01849.md
original:
  - ../../sources/papers/spider_scalable_physics_informed_dexterous_retargeting.md
summary: "SPIDER 用并行物理仿真中的采样式轨迹优化，把人体+物体的运动学参考 refinement 成动力学可行、接触意图保留的机器人轨迹；课程式虚拟接触力降低接触歧义，面向灵巧手与人形的规模化演示数据生成。"
---

# SPIDER（物理感知采样式灵巧重定向）

## 一句话定义

**SPIDER**（*Scalable Physics-Informed DExterous Retargeting*，Pan 等，arXiv:2511.09484）把跨具身迁移写成：**人体演示只提供运动学层面的任务结构与目标**，再用**大规模并行物理仿真 + 采样优化**生成可在目标机器人上执行的**动力学可行轨迹**，并显式处理**接触丰富**任务中的歧义。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Retargeting | Motion Retargeting | 将人体/动物动作映射到目标机器人骨架 |
| IK | Inverse Kinematics | 满足末端/姿态约束求解关节角的运动学逆解 |
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略的范式 |
| MPC | Model Predictive Control | 滚动时域内优化控制序列的预测控制 |
| GMR | General Motion Retargeting | 把人体/视频动作重定向为机器人可执行参考 |
| DR | Domain Randomization | 训练时随机化仿真参数以提升跨域鲁棒迁移 |
| Manipulation | Robot Manipulation | 抓取、移动、操作物体的任务总称 |

## Survey 坐标（策展索引）

### 在 Robot Learning Paper Notebooks 中

| 字段 | 内容 |
|------|------|
| 分类 | 04_Loco-Manipulation_and_WBC（[分类父节点](../overview/paper-notebook-category-04-loco-manipulation-and-wbc.md)） |
| 深读状态 | 待撰写（[PROGRESS.md](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)） |
| 总索引 | [humanoid-paper-notebooks-index](../overview/humanoid-paper-notebooks-index.md) |

## 为什么重要

- **数据瓶颈的位置**：灵巧与人形策略需要大量演示，但本体采集昂贵；人体侧数据（动捕、视频重建、VR）规模更大，却常缺力/力矩与真实接触，**纯 IK / 几何重定向**易得到「看起来像、仿真或实机不可行」的序列。
- **与「每条轨迹训一个 RL」解耦**：论文将物理一致化表述为**对控制序列的采样型优化**（退火噪声核的加权更新，思路接近采样 MPC / 交叉熵类方法），在并行仿真里直接搜索可行 rollout，而不是为每条人类片段单独维护可微策略网络。
- **接触歧义的可工程化缓解**：引入**虚拟接触引导**——早期用虚拟力把物体「粘」向期望接触几何，再随迭代放松——用课程式信号稳定**接触序列**，与无引导采样对照（论文报告成功率显著提升，量级约 **+18%**，以原文表格为准）。

## 主要技术路线

| 模块 | 输入 / 决策变量 | 作用 |
|------|-----------------|------|
| **运动学重定向** | 人体轨迹、物体轨迹与 mesh | 生成与人体对齐的**参考机器人 + 物体**位姿/速度序列（论文中的运动学前端 \(x^{\text{ref}}_{0:T}\)） |
| **并行仿真采样优化** | 控制序列 \(u_{0:T-1}\)、并行 rollout | 在接触动力学下最小化跟踪误差与控制代价；用**退火高斯扰动**的加权更新搜索可行解（不更新策略网络） |
| **虚拟接触引导** | 期望接触位形、课程进度 | 早期施加**虚拟粘附力**稳定接触序列，再逐步放松，降低多解歧义 |
| **鲁棒化与增强（可选）** | 域随机化、场景/物体参数 | 缓解仿真—实物失配；支持单演示在多物体/地形/力条件下的数据扩增 |

## 核心原理：管线总览（Mermaid）

```mermaid
flowchart LR
  subgraph in["输入（运动学）"]
    H[人体轨迹 + 物体轨迹]
    M[物体 mesh / 场景可仿真]
  end

  subgraph k["Step 1：运动学重定向"]
    IK[IK / 参考机器人+物体位姿序列]
  end

  subgraph p["Step 2：物理采样 refinement"]
    Samp[并行仿真采样优化<br/>退火噪声核]
    VG[虚拟接触引导<br/>课程式放松]
    Samp --> VG
  end

  subgraph out["输出与下游"]
    T[动力学可行控制/状态轨迹]
    R[可选：域随机化鲁棒化<br/>环境/物体增强]
    D[实机 rollout 或 RL/IL 数据集]
  end

  H --> IK
  M --> IK
  IK --> Samp
  VG --> T
  T --> R
  R --> D
```

## 工程实践
- **作为数据生成外壳**：先用运动学前端（如 GMR 类）得到参考，再在并行仿真里做采样优化，产出可 rollout 的机器人轨迹。
- **接触课程**：早期启用虚拟粘附力稳定接触序列，随迭代放松；无引导采样对照下论文报告成功率约 +18%（以原文表格为准）。
- **落地到实机**：配合域随机化与校准；网格质量、接触参数与并行吞吐决定可用规模。
- **运行入口**见下文源码运行时序图与 [sources/papers/humanoid_pnb_spider.md](../../sources/papers/humanoid_pnb_spider.md)。

## 与常见路线的关系

- **接触力目标：** [CARD](../entities/paper-card-contact-anchored-retargeting.md) 在重定向中显式保留接触力目标，并使用触觉反馈跟踪；其重定向框架无需仿真器和物体模型。


- **相对 GMR 等纯运动学前端**：GMR 类方法优先解决**骨架几何对齐**；SPIDER 假定已有（或可先做）**运动学参考**，把主计算预算花在**仿真里的动力学与接触可行性**上，产物更贴近「可 rollout 的机器人数据」。
- **相对 NMR / CEPR**：NMR 用 **RL 跟踪专家**在仿真里构造人机配对监督，再训练**前向网络**做快速推断；SPIDER 不显式以「训练大网络」为主叙事，而是强调**采样优化 + 接触课程**在跨机型数据生成上的**通用外壳**（仍可与学习式模块组合）。
- **相对 ReActor**：ReActor 用**双层 RL**联合更新「参数化参考」与「跟踪策略」；SPIDER 用**采样轨迹分布**直接优化控制序列，**不更新策略网络**，更靠近「轨迹级 MPC/CEM 式」物理修补器。
- **相对 DynaRetarget / SBTO**：同为采样物理 refinement；SPIDER 用 **SBMPC 短 horizon**，DynaRetarget 用 **incremental full-horizon SBTO**，论文在 OmniRetarget 285 motions 上报告 SBTO 成功率约 **2×** SPIDER（Table III）。
- **相对 CHORD：** [CHORD](../entities/paper-chord-contact-wrench-dexterous-manipulation.md) 在 RL 奖励里用 **接触力旋量 support function** 比较演示与执行，并作为 DexMachina/SPIDER **位置引导** 的对照基线之一；SPIDER 侧重 **轨迹级采样重定向 + 虚拟接触课程**，CHORD 侧重 **策略学习 + CWS 奖励**。
- **相对 TopoRetarget：** 后者用 **运动学 interaction mesh Laplacian** 保留 hand–object 接触结构并实时求解（~5 ms/帧），不做仿真动力学 refinement；SPIDER 侧重 **轨迹级动力学可行** 与虚拟接触课程，二者可串联（运动学参考 → 物理采样修补）。

## 局限与阅读时注意点

- **仿真—实物间隙**：论文另设**鲁棒化**段落讨论模型失配；直驱实机仍依赖 DR、校准与任务相关验证。
- **计算与场景可仿真性**：方法假设交互对象与环境可在并行仿真器里完成 rollout；网格质量、接触参数与并行吞吐决定可用规模。
- **数字主张的边界**：论文中的 **10× 相对 RL 基线**、**2.4M 帧** 等数字与具体实验设置绑定，迁移到新机器人时应视作**量级参考**而非普适常数。

## 源码运行时序图

官方实现为 [facebookresearch/spider](https://github.com/facebookresearch/spider)（项目页 [spider-project](https://jc-bao.github.io/spider-project/) 指向该仓）。主线是 **演示 → 接触/场景 → IK → MuJoCo Warp 物理采样 → 机器人轨迹**，无 RL 训练环。快速入口如 `uv run examples/run_mjwp_fast.py`；完整链路含 `process_datasets → decompose → detect_contact → generate_xml → ik_fast → run_mjwp_fast → read_to_robot`。一次完整运行如下：

```mermaid
sequenceDiagram
    autonumber
    actor U as 用户
    participant DS as process_datasets<br/>decompose
    participant CT as detect_contact
    participant XML as generate_xml
    participant IK as ik_fast
    participant MJ as run_mjwp_fast<br/>MuJoCo Warp
    participant OUT as read_to_robot
    U->>DS: 输入人手 / 物体运动
    DS->>DS: 统一格式与资产
    DS->>CT: 接触检测
    CT->>XML: 生成动力学场景 XML
    XML->>IK: IK 初值
    IK->>MJ: 物理可行采样
    MJ-->>OUT: 动态可行轨迹
    OUT-->>U: 机器人可执行 / 下游学习数据
```

- **重定向而非策略学习**：输出是轨迹资产；下游 RL/IL 另仓进行。
- **fast 示例**可跳过部分阶段做冒烟；论文级复现建议走完整 pipeline。

## 关联页面

- [MorphMPC](../entities/paper-morphmpc.md)：对照离线动作重定向：外层重选接触对应，内层做可微接触闭环 MPC。

- [Motion Retargeting（动作重定向）](../concepts/motion-retargeting.md) — 任务定义与「运动学 vs 动力学」分层坐标。
- [Motion Retargeting Pipeline（动作重定向流水线）](../concepts/motion-retargeting-pipeline.md) — 本方法在「IK → 物理修补」段的一种采样式落点。
- [GMR（通用动作重定向）](./motion-retargeting-gmr.md) — 常见运动学前站与 SPIDER 的输入接口关系。
- [NMR（神经运动重定向与人形全身控制）](./neural-motion-retargeting-nmr.md) — 另一条「仿真生成配对数据」主线，便于对照网络与优化分工。
- [ReActor（物理感知 RL 运动重定向）](./reactor-physics-aware-motion-retargeting.md) — 双层 RL 式物理一致参考生成，对照采样优化路径。
- [DynaRetarget / SBTO（增量采样式动力学重定向）](./dynaretarget-sbto-motion-retargeting.md) — SBMPC 对照：incremental full-horizon refinement。
- [TopoRetarget（交互保留灵巧重定向）](./toporetarget-interaction-preserving-dexterous-retargeting.md) — 运动学 interaction mesh 对照：实时 Laplacian 灵巧重定向；[官方代码](https://github.com/wuji-technology/toporetarget)（MIT）。
- [REGRIND（重定向引导灵巧操作 RL）](./regrind-retargeting-guided-rl.md) — 同族 mesh 重定向 + 残差 RL；论文以 SPIDER 为对照，四任务 residual RL 初始化 SR **0%**。
- [CHORD（接触力旋量引导灵巧操作）](../entities/paper-chord-contact-wrench-dexterous-manipulation.md) — 共享虚拟接触/VOC 叙事；CHORD 在 RL 奖励层用 wrench 空间替代位置匹配。
- [FlashDexRetarget（多参考 RL 灵巧重定向）](../entities/paper-flashdexretarget.md) — 以 SPIDER 命名的物体级成功判据（SR_SPIDER）报告 50 动作基准；用一个共享多参考策略替代逐段优化，并另报更严格的 SR_MT。
- [Manipulation（操作）](../tasks/manipulation.md) — 灵巧接触丰富任务的需求背景。

## 推荐继续阅读

- 论文摘要页：<https://arxiv.org/abs/2511.09484>
- arXiv HTML 全文：<https://arxiv.org/html/2511.09484v2>
- 项目首页（视频与交互可视化）：<https://jc-bao.github.io/spider-project/>
- 官方代码：<https://github.com/facebookresearch/spider>
- 网站源码仓：<https://github.com/jc-bao/spider-project>

## 参考来源

- [spider_scalable_physics_informed_dexterous_retargeting（本入库摘录）](../../sources/papers/spider_scalable_physics_informed_dexterous_retargeting.md)
- [jc-bao.github.io/spider-project（项目页索引）](../../sources/sites/jc-bao-spider-project-github-io.md)
- [jc-bao/spider-project（Pages 源码仓）](../../sources/repos/jc-bao-spider-project.md)
- [flashdexretarget_arxiv_2610_01849（FlashDexRetarget 归档）](../../sources/papers/flashdexretarget_arxiv_2610_01849.md) — 以 SPIDER 为物理采样式基线 / 成功判据参照的后续工作
- [Robot Learning Paper Notebooks · progress.json](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/progress.json)
