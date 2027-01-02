---
type: entity
tags: [paper, humanoid, motion-tracking, reinforcement-learning, unitree-g1, sim2real, teleai, sjtu, omoe, icra-2026]
status: complete
updated: 2027-01-02
arxiv: "2509.16638"
venue: "ICRA 2026"
related:
  - ../overview/paper-notebook-category-04-loco-manipulation-and-wbc.md
  - ../overview/humanoid-paper-notebooks-index.md
  - ../tasks/loco-manipulation.md
  - ../concepts/whole-body-control.md
  - ../concepts/sim2real.md
  - ../methods/imitation-learning.md
  - ../methods/reinforcement-learning.md
  - ../comparisons/humanoid-reference-motion-datasets.md
  - ./unitree-g1.md
  - ./paper-notebook-kungfubot-physics-based-humanoid-whole-body-cont.md
  - ./paper-kungfuathlete-humanoid-martial-arts-tracking.md
sources:
  - ../../sources/papers/kungfubot2_vms_icra2026.md
  - ../../sources/repos/pbhc.md
  - ../../sources/papers/humanoid_pnb_kungfubot-2.md
summary: "KungfuBot2 / VMS（TeleAI/SJTU，ICRA 2026）以混合局部-全局跟踪、正交混合专家 OMoE 与段级奖励，在单策略内掌握多样动态技能并保持分钟级长序列稳定；PBHC 仓库 2025-10 起支持 general motion tracking，可作 text-to-motion 低层控制器。"
original:
  - ../../sources/papers/kungfubot2_vms_icra2026.md
  - ../../sources/repos/pbhc.md
authors:
  - "Jinrui Han"
  - "Weiji Xie"
  - "Jiakun Zheng"
  - "Jiyuan Shi"
  - "Weinan Zhang"
  - "Ting Xiao"
  - "Chenjia Bai"
---

# KungfuBot 2（VMS — Versatile Motion Skills）

**KungfuBot 2**（*Learning Versatile Motion Skills for Humanoid Whole-Body Control*，ICRA 2026，arXiv:[2509.16638](https://arxiv.org/abs/2509.16638)，[项目页](https://kungfubot2-humanoid.github.io/)，实现见 [PBHC](https://github.com/TeleHuman/PBHC) general motion tracking）由 **TeleAI**、**SJTU**、**ECUST** 提出 **VMS** 统一全身控制器：在 **单一策略** 内学习多样动态行为，并在 **分钟级长序列** 上保持准确模仿与稳定。

> 署名核对（2027-01-02）：[arXiv:2509.16638v1 作者元数据](https://arxiv.org/abs/2509.16638v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

VMS 用 **局部保真 + 全局轨迹一致** 的混合跟踪目标、**正交混合专家 OMoE** 与 **段级未来窗口奖励**，让单策略覆盖步态、球类、踢腿、武术与长舞蹈序列，并在仿真/真机优于 ExBody2、GMT，还可对接 text-to-motion 高层规划。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VMS | Versatile Motion Skills | 本文统一全身控制器框架名 |
| OMoE | Orthogonal Mixture-of-Experts | 正交化专家子空间，促进技能专业化与组合 |
| MoE | Mixture of Experts | 多专家路由；OMoE 对其正交约束扩展 |
| WBT | Whole-Body Tracking | 全身运动模仿任务 |
| GMT | General Motion Tracking | 领域通用称呼；本文对比基线之一 |
| BC | Behavior Cloning | 与 RL 跟踪互补的模仿范式（本文非主路径） |
| G1 | Unitree G1 Humanoid | 真机验证平台 |
| PBHC | Physics-Based Humanoid Control | 官方代码库，含 v1/v2 训练栈 |

## 为什么重要

- **单策略多技能：** 走路、正步、跑步、羽毛球、多样踢腿、武术、长舞蹈/武术序列共用 **一个控制器**——迈向 general-purpose humanoid 低层 WBC。
- **长时域稳健：** 按时长分组评测显示基线随序列变长退化，VMS **维持低误差**——对舞台表演、套路武术等 **分钟级** 任务关键。
- **混合跟踪解决漂移与失衡：** 纯全局跟踪在急转跑动累积误差；逐步匹配在侧踢/急转易失稳；**段级短未来窗口** 兼顾风格与稳定性。
- **可扩展为通用底座：** 项目页展示 **text-to-motion** 指令跟踪与 **少量微调** 适应空翻等 OOD 技能——适合作为高层 VLA/规划器的低层执行器。

## 核心信息

| 字段 | 内容 |
|------|------|
| 机构 | 中国电信人工智能（TeleAI）；上海交通大学（SJTU）；华东理工大学（ECUST） |
| 会议 | ICRA 2026 |
| 框架名 | VMS（Versatile Motion Skills） |
| 代码 | <https://github.com/TeleHuman/PBHC>（2025-10 general motion tracking） |
| 对比基线 | ExBody2、GMT 等 |

## 流程总览

```mermaid
flowchart TB
  subgraph input [输入与参考]
    mot["多样人类 motion 库\n步态 / 球类 / 武术 / 舞蹈"]
    hyb["混合跟踪目标\n局部 fidelity + 全局 consistency"]
    mot --> hyb
  end
  subgraph policy [VMS 策略]
    omoe["OMoE 骨干\n正交专家 · 复杂度自适应路由"]
    seg["段级跟踪奖励\n短未来窗口"]
    hyb --> omoe --> seg
  end
  subgraph out [输出与扩展]
    sim["仿真跟踪"]
    real["G1 真机 · 分钟级序列"]
    t2m["text-to-motion 低层控制器"]
    ood["少量微调 · OOD 空翻等"]
    seg --> sim --> real
    seg --> t2m
    seg --> ood
  end
```

## 核心机制（归纳）

### 1）Hybrid Tracking Objective

- **局部：** 关节/身体部位姿态与速度保真。
- **全局：** 根轨迹/位移一致性，避免仅跟踪根速度带来的 **全局漂移**。
- 可视化对比：快速跑动急转时纯全局失败；侧踢时逐步匹配失稳；VMS 段级窗口 **平滑过渡且保风格**。

### 2）OMoE（Orthogonal Mixture-of-Experts）

- 相对标准 MoE/MLP：**更低跟踪误差、更好泛化**。
- 正交约束使各专家学习 **区分技能子空间**；重复步态（走路）激活少数专家，多变舞蹈激活更多专家——体现 **按需组合**。

### 3）Segment-Level Tracking Reward

- 放松逐步刚性对齐，在短 **未来时间窗** 内评估跟踪质量。
- 对 **全局位移误差** 与 **瞬时失衡** 更鲁棒，支撑长序列。

## 实验与真机

- **主指标：** 局部与全局误差均优于 ExBody2、GMT；同时控制根位置漂移。
- **长序列：** 按时长分桶，基线随时长退化，VMS 稳健。
- **真机：** 风格化 locomotion、羽毛球/抛球/挥拍、多样踢腿、武术、Charleston/自由舞/长武术套路等（见 [项目页](https://kungfubot2-humanoid.github.io/)）。
- **下游：** 自然语言 text-to-motion；极限 OOD 技能少量微调。

## 与其他工作对比

- **vs 通用全身跟踪基线（ExBody2、GMT）：** VMS 在局部姿态保真与全局轨迹一致性两类误差上均优于 ExBody2 与 GMT，并有效控制根位置漂移；按动作时长分桶评测显示，基线随序列变长明显退化，而 VMS 在分钟级长序列上保持低误差与稳定。
- **架构消融（OMoE vs 标准 MoE / MLP）：** 相比标准 MoE 与 MLP，正交混合专家（OMoE）带来更低跟踪误差与更好泛化；专家路由随动作复杂度自适应组合（重复步态激活少数专家，多变舞蹈激活更多专家）。
- **vs 前作 [KungfuBot v1](./paper-notebook-kungfubot-physics-based-humanoid-whole-body-cont.md)：** v1 侧重物理约束 motion 清洗 + 双层自适应容差课程下的高动态单技能学习；KungfuBot 2（VMS）则面向单策略覆盖多技能与分钟级长序列（混合局部-全局跟踪目标 + OMoE + 段级未来窗口奖励），对应 PBHC 仓库 2025-10 起的 `general motion tracking` 分支。
- **vs 姊妹工作 [KungFuAthleteBot](./paper-kungfuathlete-humanoid-martial-arts-tracking.md)：** KungFuAthleteBot 侧重运动员级武术数据集统计与 tracking + 跌倒 recovery 整合；KungfuBot 2 侧重多技能统一控制、长序列防漂移以及作为 text-to-motion 高层规划器的低层执行底座。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant A as eval_agent.py
  participant B as 训练配置与 checkpoint
  participant C as HumanoidVerse 环境
  participant D as 策略
  A->>B: 恢复训练配置与检查点
  A->>C: 创建任务、加载参考动作
  A->>D: 恢复策略并进入评测
  C->>D: 提供对齐的环境观测
  D->>C: 执行策略动作并推进仿真
```

以 PBHC 仿真评测入口为例。

> 核对依据（2026-12-07）：[`TeleHuman/PBHC@ffac5cde`](https://github.com/TeleHuman/PBHC/tree/ffac5cded61fe78b39b051f09ac2ed0f6a1ccea0) 的 [`README.md`](https://github.com/TeleHuman/PBHC/blob/ffac5cded61fe78b39b051f09ac2ed0f6a1ccea0/README.md)、[`humanoidverse/eval_agent.py`](https://github.com/TeleHuman/PBHC/blob/ffac5cded61fe78b39b051f09ac2ed0f6a1ccea0/humanoidverse/eval_agent.py)。

## 工程实践

- **基于 PBHC 2025-10 主干部署长序列通用跟踪**：调用 `TeleHuman/PBHC` 新版 `general motion tracking` 分支时，保持局部轮廓保真 + 全局轨迹一致混合目标与正交混合专家（OMoE）路由结构，确保分钟级武术与舞蹈多动作切换不积累全局漂移，并通过少量 OOD 微调解锁空翻等新技能或接入高层 text-to-motion 接口。

## 结论

**单策略覆盖多样动态技能并稳住分钟级长序列，靠的是混合跟踪目标 + OMoE + 段级未来窗口奖励，而不是把 KungfuBot v1 的高动态课程直接加宽。**

1. **局部保真与全局轨迹要一起抓** — 纯全局急转易漂，逐步匹配侧踢易失稳；段级短未来窗口兼顾风格与稳定。
2. **OMoE 用正交子空间做技能组合** — 相对标准 MoE/MLP 更低跟踪误差、更好泛化；重复步态少专家、多变舞蹈多专家。
3. **长序列是主验收轴** — 按时长分桶时基线随时长退化，VMS 维持低误差；真机覆盖风格化 locomotion、球类、踢腿、武术与长舞蹈套路。
4. **可当高层规划的低层底座** — 支持 text-to-motion 指令跟踪；空翻等 OOD 用少量微调扩展，不必为每技能重训整网。
5. **读代码对齐 PBHC general motion tracking** — 2025-10 后对应 v2；勿与 v1 高动态单技能+自适应容差课程混为同一设定。

## 局限与风险

1. **VMS ≠ KungfuBot v1 小改：** v1 侧重 **高动态单技能 + 自适应容差课程**；v2 是 **多技能架构（OMoE + 混合目标 + 段奖励）** 问题设定不同。
2. **仓库分支：** 读 PBHC 时注意 2025-10 后 **general motion tracking** 对应 v2；v1 方法与 checkpoint 仍在同库但配置不同。
3. **与 loco-manip 161 综述条目一致：** 教师-学生/特权信息训练脉络与 [loco_manip_161 摘录](../../sources/papers/loco_manip_161_survey_013_kungfubot2.md) 相符，但实体页以项目页/论文为准。

## 关联页面

- **前作：** [KungfuBot v1](./paper-notebook-kungfubot-physics-based-humanoid-whole-body-cont.md) — 高动态武术 + 自适应课程
- **姊妹：** [KungFuAthleteBot](./paper-kungfuathlete-humanoid-martial-arts-tracking.md) — 数据集 + recovery
- **方法：** [imitation-learning](../methods/imitation-learning.md)、[reinforcement-learning](../methods/reinforcement-learning.md)
- **概念：** [whole-body-control](../concepts/whole-body-control.md)、[sim2real](../concepts/sim2real.md)
- **代码：** [pbhc.md](../../sources/repos/pbhc.md)

## 参考来源

- [kungfubot2_vms_icra2026.md](../../sources/papers/kungfubot2_vms_icra2026.md) — 项目页+论文策展
- [pbhc.md](../../sources/repos/pbhc.md) — PBHC 官方仓库
- [humanoid_pnb_kungfubot-2.md](../../sources/papers/humanoid_pnb_kungfubot-2.md) — Paper Notebooks 索引锚点

## 推荐继续阅读

- KungfuBot2 项目页：<https://kungfubot2-humanoid.github.io/>
- PBHC 仓库：<https://github.com/TeleHuman/PBHC>
- 论文 PDF：<https://arxiv.org/abs/2509.16638>
