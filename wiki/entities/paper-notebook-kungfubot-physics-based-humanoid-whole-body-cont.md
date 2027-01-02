---

type: entity
tags: [paper, humanoid, motion-tracking, martial-arts, reinforcement-learning, unitree-g1, sim2real, teleai, sjtu, hit, shanghaitech, neurips-2025]
status: complete
updated: 2027-01-02
arxiv: "2506.12851"
code: https://github.com/TeleHuman/PBHC
venue: "NeurIPS 2025"
related:
  - ../overview/paper-notebook-category-14-human-motion.md
  - ../overview/humanoid-paper-notebooks-index.md
  - ../tasks/loco-manipulation.md
  - ../concepts/motion-retargeting.md
  - ../concepts/whole-body-control.md
  - ../concepts/sim2real.md
  - ../concepts/curriculum-learning.md
  - ../methods/reinforcement-learning.md
  - ../comparisons/humanoid-reference-motion-datasets.md
  - ./unitree-g1.md
  - ./paper-notebook-kungfubot-2.md
  - ./paper-kungfuathlete-humanoid-martial-arts-tracking.md
  - ./paper-notebook-robotdancing-residual-action-rl-enables-robust-l.md
sources:
  - ../../sources/papers/kungfubot_pbhc_neurips2025.md
  - ../../sources/repos/pbhc.md
  - ../../sources/papers/humanoid_pnb_kungfubot-physics-based-humanoid-whole-body-cont.md
summary: "KungfuBot（TeleAI/SJTU 等，NeurIPS 2025）以多阶段 SMPL motion 处理 + 双层优化自适应跟踪容差课程 + 非对称 actor-critic RL，在 Unitree G1 真机复现武术/舞蹈高动态技能；官方实现 PBHC 开源 IsaacGym→MuJoCo/真机管线。"
original:
  - ../../sources/papers/kungfubot_pbhc_neurips2025.md
  - ../../sources/repos/pbhc.md
authors:
  - "Weiji Xie"
  - "Jinrui Han"
  - "Jiakun Zheng"
  - "Huanyu Li"
  - "Xinzhe Liu"
  - "Jiyuan Shi"
  - "Weinan Zhang"
  - "Chenjia Bai"
  - "Xuelong Li"
---

# KungfuBot（Physics-Based Highly-Dynamic WBT）

**KungfuBot**（*Physics-Based Humanoid Whole-Body Control for Learning Highly-Dynamic Skills*，NeurIPS 2025，arXiv:[2506.12851](https://arxiv.org/abs/2506.12851)，[项目页](https://kungfubot.github.io/)，[PBHC](https://github.com/TeleHuman/PBHC)）由 **中国电信人工智能（TeleAI）**、**上海交通大学（SJTU）** 等提出：在 physics-based 框架下，让人形通过模仿人类 **高动态** 行为（武术、舞蹈）获得稳定全身控制，并 **成功部署于 Unitree G1**。

> 署名核对（2027-01-02）：[arXiv:2506.12851v3 作者元数据](https://arxiv.org/abs/2506.12851v3)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

KungfuBot 用「提取—滤波—校正—重定向」的物理约束 motion 管线清洗参考轨迹，再以 **根据跟踪误差动态调节容差的双层优化课程** 训练 **非对称 actor-critic** 策略，使 G1 在真机稳定执行踢腿、旋子、太极等高难 WBT。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| PBHC | Physics-Based Humanoid Control | TeleHuman 官方代码库名（实现 KungfuBot 系列） |
| WBT | Whole-Body Tracking | 全身关节/根轨迹模仿类 RL 任务 |
| SMPL | Skinned Multi-Person Linear Model | 统一人体 motion 表示；PBHC 管线中间格式 |
| RL | Reinforcement Learning | IsaacGym + PPO（rsl_rl）训练模仿策略 |
| CoM | Center of Mass | 质心；motion 处理与奖励中用于物理约束 |
| G1 | Unitree G1 Humanoid | 论文真机平台 |
| WBC | Whole-Body Control | 协调全身关节完成动态技能的控制层 |
| Sim2Real | Simulation to Real | IsaacGym 训练 → MuJoCo 验证 → G1 部署 |

## 为什么重要

- **突破低速跟踪天花板：** 相较仅能跟踪平滑慢速动作的基线，在 **高动态武术/舞蹈** 上显著降低跟踪误差，且 **可真机部署**（非仅仿真 oracle）。
- **自适应课程而非手工调参：** 将跟踪精度容差写成 **双层优化**，按当前误差自动调节——比固定 tracking factor 在各动作上更稳健（项目页消融）。
- **可复现端到端栈：** [PBHC](https://github.com/TeleHuman/PBHC) 公开 motion 处理（GVHMR/Mink/PHC）+ IsaacGym 训练 + MuJoCo/真机接口，1000+ stars 社区基准。
- **谱系入口：** 同团队 [KungfuBot 2](./paper-notebook-kungfubot-2.md) 扩展为 **VMS 多技能长序列**；[KungFuAthleteBot](./paper-kungfuathlete-humanoid-martial-arts-tracking.md) 从 **运动员数据集 + recovery** 角度互补。

## 核心信息

| 字段 | 内容 |
|------|------|
| 机构 | 中国电信人工智能（TeleAI）；上海交通大学（SJTU）；华东理工大学（ECUST）；哈尔滨工业大学（HIT）；上海科技大学（ShanghaiTech） |
| 会议 | NeurIPS 2025 |
| 平台 | Unitree G1；IsaacGym 训练，MuJoCo sim2sim |
| 代码 | <https://github.com/TeleHuman/PBHC> |
| 许可 | CC BY-NC 4.0（禁止商业演示） |

## 流程总览

```mermaid
flowchart TB
  subgraph data [Motion 处理]
    src["多源输入\n视频 / LAFAN / AMASS"]
    smpl["统一 SMPL 格式\nmotion_source/"]
    ret["滤波 · 校正 · 重定向\nMink 或 PHC → G1"]
    qa["可视化质检\nsmpl_vis / robot_motion_process"]
    src --> smpl --> ret --> qa
  end
  subgraph train [自适应模仿 RL]
    bilevel["双层优化\n动态跟踪容差课程"]
    asym["非对称 actor-critic\nPPO / rsl_rl"]
    qa --> bilevel --> asym
  end
  subgraph deploy [部署]
    ig["IsaacGym 训练"]
    mj["MuJoCo 验证"]
    g1["Unitree G1 真机"]
    asym --> ig --> mj --> g1
  end
```

## 核心机制（归纳）

### 1）多阶段 Motion 处理

- **目标：** 在重定向前尽可能满足 **物理可行性**（支撑相、脚滑抑制、动态一致性）。
- **PBHC 实现：** 视频经 GVHMR；可选用 MaskedMimic/Mink 或 PHC 重定向；IPMAN 相关滤波；输出 G1 关节轨迹供 RL。

### 2）自适应 Motion Tracking（Bi-Level Curriculum）

- 将「可接受的跟踪偏差」作为 **可学习/可优化变量**，随 **当前 episode 跟踪误差** 调整——难动作自动放宽、易动作收紧。
- **对比固定 factor：** 项目页显示自适应机制在各 motion 上接近最优；固定 variant 对不同动作表现分化明显。

### 3）非对称 Actor-Critic

- Critic 可使用 **特权信息**（如完整参考、接触）；Actor 仅 **部署可得观测**——与后续 KungfuBot2 教师-学生脉络一致，但 v1 侧重 **单技能高动态** 而非多专家泛化。

## 实验与真机

- **仿真：** 多难度 motion 集上 PBHC **一致优于** 可部署基线，接近 oracle；Tai Chi 等 sim-to-real 根轨迹形态对齐（真机根位姿不可测，实验固定原点）。
- **真机（G1）：** Jump/roundhouse/side/front/back kick、360° spin、舞蹈、李小龙 pose、组合拳、马步、太极、stretch leg 等（见 [项目页](https://kungfubot.github.io/) 视频）。

## 与其他工作对比

- **vs 可部署基线与特权 Oracle：** 在多难度 motion 集合仿真评测中，KungfuBot（PBHC）在各难度级别上均一致优于可部署基线，性能接近特权观测 oracle（MaskedMimic 除外）。
- **课程机制内部消融（双层自适应容差 vs 固定 tracking factor）：** 项目页消融表明，随当前跟踪误差动态调参的双层优化课程在各类高动态动作上均可接近最优，而固定 tracking factor 变体在不同难度动作间表现分化明显。
- **vs 续作 [KungfuBot 2 / VMS](./paper-notebook-kungfubot-2.md)：** v1 聚焦单技能高动态动作与自适应跟踪容差课程；v2（VMS）转为面向单策略多技能覆盖与分钟级长序列稳定（混合局部-全局目标 + OMoE + 段级奖励）。
- **vs 同领域高动态/长时程工作：** [KungFuAthleteBot](./paper-kungfuathlete-humanoid-martial-arts-tracking.md) 侧重武术运动员数据集与 tracking + 跌倒 recovery 整合；[RobotDancing](./paper-notebook-robotdancing-residual-action-rl-enables-robust-l.md) 聚焦长时程舞蹈并在其 Table V 中将 KungfuBot-style 作为同协议重实现基线对比选择性残差动作与长尾采样。

## 源码运行时序图

官方实现 [TeleHuman/PBHC](https://github.com/TeleHuman/PBHC)（KungfuBot）：重定向 `mink_retarget/` 或 `phc_retarget/`；训练 `humanoidverse/train_agent.py +simulator=isaacgym +exp=motion_tracking`；评估 `eval_agent.py`；部署 `humanoidverse/urci.py +simulator=mujoco +checkpoint=…onnx`。一次完整运行如下：

```mermaid
sequenceDiagram
    autonumber
    actor U as 用户
    participant MOT as 视频 / AMASS
    participant RET as mink / phc_retarget
    participant TR as train_agent.py
    participant GYM as Isaac Gym
    participant EV as eval_agent.py
    participant URCI as urci.py MuJoCo / 真机
    U->>MOT: 准备运动来源
    MOT->>RET: SMPL → G1 参考
    U->>TR: +exp=motion_tracking
    loop 跟踪 RL
        TR->>GYM: rollout
        GYM-->>TR: 跟踪奖励
        TR->>TR: 更新并导出
    end
    U->>EV: 评估 checkpoint
    EV-->>URCI: ONNX
    U->>URCI: +checkpoint=…onnx
    URCI-->>U: 仿真 / 真机武术跟踪
```

- **motion pipeline 与 policy pipeline 分离**：换重定向后端不必改训练脚本接口。
- **URCI** 是统一机器人控制入口，仿真与真机靠 `+simulator=` 切换。

## 工程实践

- **严格执行多阶段数据质检与双层容差训练**：在官方 [PBHC](https://github.com/TeleHuman/PBHC)（CC BY-NC 4.0）管线中先通过 `smpl_vis` 与物理接触滤波器清除重定向高难动作中的穿透与速度突变，再启用基于跟踪误差动态收窄的双层优化课程，并在 IsaacGym 收敛后用 MuJoCo sim2sim 单独核对关节峰值扭矩与足端触地冲击再上真机 G1。

## 结论

**高动态 WBT 的关键不是固定 tracking factor，而是物理约束 motion 管线 + 按误差自适应的双层容差课程。**

1. **参考先可行** — 提取–滤波–校正–重定向（GVHMR / Mink / PHC 等）尽量满足支撑相、脚滑抑制与动态一致性，再进 RL。
2. **自适应课程** — 将可接受跟踪偏差写成双层优化变量，随当前误差放宽/收紧；项目页显示相对固定 factor 更稳、更接近各动作最优。
3. **非对称 AC** — Critic 可用特权信息，Actor 仅部署可得观测；v1 侧重单技能高动态，多技能长序列见 KungfuBot 2。
4. **评测读法** — 仿真上一致优于可部署基线、接近 oracle；G1 真机覆盖踢腿、旋子、太极、舞蹈等（根位姿真机不可测时实验固定原点）。
5. **复现栈** — PBHC：`mink/phc_retarget` → IsaacGym `train_agent` → `urci.py` 切 MuJoCo/真机；注意 CC BY-NC，且仓内已混入 v2 模块勿混淆。
6. **同域分工** — 相对 KungFuAthleteBot 的数据集+recovery，本文抓单技能高动态与自适应容差。

## 局限与风险

1. **PBHC ≠ 仅论文代码：** 2025-10 起同一仓库已支持 KungfuBot2 **general motion tracking**——读 README 时区分 v1 论文方法与 v2 VMS 模块。
2. **不是纯 BC：** 核心是 **physics-based RL 模仿** + 课程，而非行为克隆直接回归关节角。
3. **与 KungFuAthlete 不同重点：** 后者强调 **运动员级数据集统计 + tracking∪recovery**；KungfuBot v1 强调 **单技能高动态 + 自适应容差**。

## 关联页面

- [策略优化](../methods/policy-optimization.md) — 延伸阅读，了解策略学习的优化目标。
- [模仿学习](../methods/imitation-learning.md) — 延伸阅读，了解从示范或参考动作学习。
- **续作：** [KungfuBot 2 / VMS](./paper-notebook-kungfubot-2.md) — 单策略多技能、OMoE、段级奖励、长序列
- **姊妹：** [KungFuAthleteBot](./paper-kungfuathlete-humanoid-martial-arts-tracking.md) — 武术数据集 + 跌倒恢复
- **长时程对照：** [RobotDancing](./paper-notebook-robotdancing-residual-action-rl-enables-robust-l.md) — 选择性残差动作 + 长尾采样；Table V 将 KungfuBot-style 作同协议重实现基线
- **概念：** [motion-retargeting](../concepts/motion-retargeting.md)、[curriculum-learning](../concepts/curriculum-learning.md)、[sim2real](../concepts/sim2real.md)
- **平台：** [Unitree G1](./unitree-g1.md)
- **代码：** [pbhc.md](../../sources/repos/pbhc.md)

## 参考来源

- [kungfubot_pbhc_neurips2025.md](../../sources/papers/kungfubot_pbhc_neurips2025.md) — 项目页+论文策展
- [pbhc.md](../../sources/repos/pbhc.md) — 官方仓库与模块说明
- [humanoid_pnb_kungfubot-physics-based-humanoid-whole-body-cont.md](../../sources/papers/humanoid_pnb_kungfubot-physics-based-humanoid-whole-body-cont.md) — Paper Notebooks 索引锚点

## 推荐继续阅读

- KungfuBot 项目页：<https://kungfubot.github.io/>
- PBHC 仓库：<https://github.com/TeleHuman/PBHC>
- OpenReview：<https://openreview.net/forum?id=LCPoXt0pzm>
