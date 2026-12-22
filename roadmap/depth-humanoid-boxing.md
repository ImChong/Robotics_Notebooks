# 人形拳击（Humanoid Boxing）

**首屏导读**：

- **为谁**：想让两台人形机器人在擂台上像人一样对打的人。
- **路径**：Stage 0 按控制来源分支。自主策略走 Stage 1–3，遥操作走动作映射与失联保护。两支在 Stage 4 汇合，完成仿真验收后可选 Stage 5。
- **纵深路线**：[运动控制主路线](motion-control.md)的一条分支。

## 按目标选读

<a id="study-guide"></a>

- **起步**　有全身控制器就从[遥操作](../wiki/tasks/teleoperation.md)回放开始，区分指令到达、授权与实际执行。要训练自主策略，再走 Stage 1–3。
- **任务选读**　两支共用[仿真保护验收](#lab-d24)（T3）。遥操作注入断流和旧帧，自主分支注入接触扰动。出现越界、未授权恢复或停稳超时就单列失败回合。
- **研究复现**　从参考跟踪到 [RoboStriker](../wiki/entities/paper-notebook-robostriker.md) 的分层决策。固定低层策略、保护逻辑与仿真扰动，在同一组参考动作上比较固定调度与学习调度的失衡率和接管次数。
- **带回主线**　向 [M08](motion-control.md#module-m08) 提交触发、接管、停稳和复位时刻。无接触台架只能验证受测保护链路。

## 路线一览

```mermaid
flowchart LR
  S0["<b>Stage 0</b><br/>全景与前置<br/><em>对抗全身任务 · 自主 vs 遥操作</em>"]
  S1["<b>Stage 1</b><br/>跟踪基座<br/><em>拳击 MoCap → 重定向 → 全身跟踪</em>"]
  S2["<b>Stage 2</b><br/>技能潜空间<br/><em>跟踪技能蒸馏成动作流形</em>"]
  S3["<b>Stage 3</b><br/>对抗自博弈<br/><em>零和博弈 / LS-NFSP</em>"]
  Tele["遥操作分支<br/><em>动作映射 / 失联保护</em>"]
  S4["<b>Stage 4</b><br/>共同安全验收<br/><em>限幅 / 跌倒保护 / 停机</em>"]
  S5["<b>Stage 5</b><br/>进阶方向<br/><em>类人度评测 / 体育谱系 / 赛事产业</em>"]

  S0 -->|自主| S1 --> S2 --> S3 --> S4
  S0 -->|遥操作| Tele --> S4
  S4 -->|选学| S5
  S4 -.->|选做| Bench["无接触台架复测"]

  classDef stage fill:#3a1414,stroke:#c0392b,stroke-width:2px,color:#fff
  class S0,S1,S2,S3,Tele,S4,S5 stage
```

## 这条路径怎么用

- 自主分支从全身跟踪出发，把技能蒸馏到潜空间，再训练双智能体自博弈。
- 遥操作分支可以复用已有全身控制器，在仿真中回放操作员指令，检查映射、超时和恢复。无需训练自博弈策略。
- 任一分支均可在 Stage 4 完成 **[T3 仿真](motion-control.md#practice-evidence)**。无接触台架实测选做，接管和停机记录带回[主线 L6](motion-control.md#l6-sim2real-chain)。

**和主路线的关系：**
- 自主分支衔接主路线 L5.3（模仿学习），Stage 1 的跟踪基座与 [动作重定向纵深](depth-motion-retargeting.md)、[BFM 纵深](depth-bfm.md) 的 DeepMimic 谱系高度重叠
- 潜空间技能表示是 [BFM 纵深](depth-bfm.md) 的核心对象，本路线聚焦"在这个潜空间上打对抗博弈"
- 对球而不是对人的竞技任务（追球、射门、多机配合）在 [人形足球纵深](depth-humanoid-soccer.md) 展开

---

## Stage 0 全景与前置：对抗全身任务与两条产品路线

**先钉死问题结构：拳击同时叠加了类人动作、实时对抗与全接触三重约束，且存在自主与遥操作两条完全不同的技术路线。**

### 前置知识
- **自主**　掌握主路线 [L5.1（RL 基础）](motion-control.md#l5-1-rl-basics)与 [L5.3（模仿学习）](motion-control.md#l5-3-imitation-learning)，能在仿真中训练跟踪策略。可参考[模仿学习纵深](depth-imitation-learning.md) Stage 0–2 与 Stage 4。
- **遥操作**　理解反馈控制、采样周期和关节限幅，能按[遥操作纵深](depth-teleoperation.md) Stage 2 把输入映射为机器人指令。

### 核心问题
- 拳击为什么难：对手构成非平稳环境、拳拳到肉的接触不可回避、观众还要求动作像人
- 自主路线（双智能体 RL 互博）与遥操作路线（VR 真人 pilot + 动作映射）各自的技术栈与评价指标
- 动作类人度差距在哪：Motion Turing Test 表明拳击/跳跃/跑步这类动态行为是人形离真人最远的地方

### 推荐做什么
- 对照读 RoboStriker（自主）与 REK（遥操作）两页，列一张"策略来源 / 安全机制 / 评价指标"对照表
- 看一场 REK 或 Unitree 拳击演示录像，标注哪些动作像预设脚本、哪些像实时反应
- **遥操作分支练习**　在仿真中把一段带时间戳的动作映射到全身控制器。设定指令有效期、失联后的保护动作和恢复授权条件，保存正常回放供 Stage 4 对照。

### 推荐读什么
- [RoboStriker](../wiki/entities/paper-notebook-robostriker.md) — 自主人形拳击的分层决策代表，本路线的锚点论文
- [REK 人形格斗联赛](../wiki/entities/rek.md) — VR 遥操作全接触格斗的产业样本
- [URKL 人形格斗联赛](../wiki/entities/urkl.md) — EngineAI 统一 T800 **自主算法** 格斗联赛（官方 FAQ 宣称将开源本届赛事相关代码）
- [Towards Motion Turing Test](../wiki/entities/paper-notebook-towards-motion-turing-test.md) — 拳击类动态行为的类人度差距量化
- [Teleoperation 任务页](../wiki/tasks/teleoperation.md) — 竞技向全身遥操作的谱系位置

### 学完输出什么
- 能说清自主拳击与遥操作格斗是两个不同的问题，各自卡在哪
- 对"类人、对抗、接触"三重约束如何互相牵制有明确的问题地图
- 自主分支进入 Stage 1。遥操作分支带着动作映射表、失联保护逻辑和正常回放进入 Stage 4。

---

## Stage 1 跟踪基座：拳击 MoCap → 重定向 → 全身跟踪

**一切从数据开始：先让单台机器人把真人拳击动作（直拳、勾拳、闪避、步法）高保真跟下来。**

### 前置知识
- Stage 0 内容
- [动作重定向纵深](depth-motion-retargeting.md) Stage 0–3 水平（知道 GMR 类重定向管线怎么跑）

### 核心问题
- 拳击 MoCap 的特殊性：出拳速度快、重心转移剧烈、上下肢强耦合，重定向误差直接毁掉发力链
- 全身跟踪策略怎么训：DeepMimic 谱系的跟踪 reward 与课程设计（RoboStriker 用 46 段约 14 分钟 Xsens 数据经 GMR 重定向到 G1）
- 跟踪与风格的边界：什么时候需要 AMP 式风格先验补充逐帧跟踪

### 推荐做什么
- 找一段公开拳击 MoCap（或用视频重建），经 GMR 重定向到 G1 类人形，在仿真里训一个跟踪策略
- 对比"逐帧跟踪 reward"与"跟踪 + AMP 风格"两种训法下出拳动作的力量感差异

### 推荐读什么
- [WBT 纵深](../wiki/overview/hub-wbt.md) 与 [Whole-Body Tracking Pipeline](../wiki/concepts/whole-body-tracking-pipeline.md)
- [GMR 重定向](../wiki/methods/motion-retargeting-gmr.md) 与 [Motion Retargeting](../wiki/concepts/motion-retargeting.md)
- [DeepMimic](../wiki/methods/deepmimic.md) 与 [AMP](../wiki/methods/amp-reward.md)
- [Query：人形运动跟踪方法选型](../wiki/queries/humanoid-motion-tracking-method-selection.md)

### 学完输出什么
- 一个能在仿真里跟踪拳击动作片段的全身策略
- 能判断一段拳击动作跟不好时，问题出在重定向、reward 还是课程

---

## Stage 2 技能潜空间：把跟踪技能蒸馏成动作流形

**先把类人技能压缩成低维潜空间，再让高层策略选择技能，降低直接在电机空间自博弈的探索难度。**

### 前置知识
- Stage 1 内容
- 变分自编码 / 对抗蒸馏的基本概念

### 核心问题
- 为什么要潜空间：高层博弈策略在潜空间选"动作意图"，利用已学技能先验缩小搜索范围、改善动作风格与训练稳定性；有界 latent 本身不证明任意状态和接触下的动作都可行
- 潜空间怎么构造：RoboStriker 的单位超球面流形、PULSE 的 AMASS 预训练 latent、ASE 的对抗技能嵌入各自的取舍
- 技能覆盖与流形平滑的张力：拳击需要的闪避/步法/组合拳是否都被流形覆盖
- 这一层与 BFM 的关系：拳击潜空间就是一个专项化的行为基础模型

### 推荐做什么
- 把 Stage 1 的多段跟踪技能蒸馏进一个 latent 空间，在随机采样与状态扰动下记录摔倒率、关节限位和力矩越界；有限样本通过不等于所有 latent 都安全
- 在 latent 空间做插值，观察"直拳 → 勾拳"之间的过渡动作是否自然

### 推荐读什么
- [RoboStriker](../wiki/entities/paper-notebook-robostriker.md) — 超球面潜空间动作流形的蒸馏做法
- [ASE](../wiki/methods/ase.md) — 对抗技能嵌入
- [SMPLOlympics](../wiki/entities/smplolympics.md) — PULSE latent 作分层 RL 动作空间的体育任务对照
- [BFM 纵深路线](depth-bfm.md) — 潜空间行为先验的展开版

### 学完输出什么
- 一个覆盖出拳/闪避/步法的潜空间技能流形，附随机采样与插值的可行性检查
- 能说清超球面流形、PULSE latent、ASE 嵌入三种构造的适用场景

---

## Stage 3 对抗自博弈：两玩家零和博弈与 LS-NFSP

**核心战场：把拳击建成两玩家零和马尔可夫博弈，在潜空间上用自博弈逼出攻防策略。**

### 前置知识
- Stage 2 内容
- 博弈论基础：纳什均衡、fictitious play 的直觉

### 核心问题
- 朴素自博弈为什么会循环相克（剪刀石头布式震荡），NFSP / 平均策略怎么稳住
- LS-NFSP：把 Neural Fictitious Self-Play 搬到潜空间后，训练稳定性与动作质量怎么同时保住
- 交替冻结自博弈（SMPLOlympics 击剑/拳击的做法）与并行 NFSP 的取舍
- 对手建模与课程：从固定对手、历史对手池到完整自博弈的渐进路径
- reward 设计：击中/被击中/失衡之外，怎么防止策略退化成"抱团"或"逃跑"

### 推荐做什么
- 在仿真里先跑一个"固定对手 → 历史对手池 → 自博弈"的三段课程，记录策略是否出现循环相克
- 复现一个简化版潜空间自博弈（哪怕 2D 简化模型），对比直接关节空间自博弈的收敛差异

### 推荐读什么
- [RoboStriker](../wiki/entities/paper-notebook-robostriker.md) — LS-NFSP 的完整做法
- [SMPLOlympics](../wiki/entities/smplolympics.md) — 拳击/击剑交替自博弈基线
- [MARL](../wiki/methods/marl.md) — 多智能体训练范式总览
- Bansal et al., *Emergent Complexity via Multi-Agent Competition* — [arXiv:1710.03748](https://arxiv.org/abs/1710.03748)：MuJoCo 人形对抗自博弈起点
- [PhysicsPingPong](../wiki/methods/table-tennis-strategy-skill-learning.md) — agent–agent 对打的邻接样本

### 学完输出什么
- 一个在仿真里能攻防转换的双智能体拳击对局
- 能解释 LS-NFSP 相对朴素自博弈解决了什么、代价是什么

---

## Stage 4 真机与安全：高冲击接触、跌倒保护与硬件耐久

**两条分支都要验证保护逻辑何时接管、多久停稳、何时允许恢复。** 碰撞、跌倒和通信故障只在仿真中注入，练习无需实机对打。

### 前置知识
- 自主分支用 Stage 3 的策略，遥操作分支用 Stage 0 的动作映射和失联保护逻辑，任选其一。
- 选做台架验证前先核对[主线 L6](motion-control.md#l6-sim2real-chain)的接口与保护检查项。

### 核心问题
- 高冲击 sim2real：拳套接触、被击穿扰动的动力学在仿真里怎么建模
- 跌倒保护：检测不可避免的摔倒并切换保护姿态，减少传感器/执行器/结构件损伤
- 力矩与速度限幅、紧急停机：竞技强度与硬件安全的边界怎么划
- 耐久工程：数十 kg 级电驱人形承受反复打击的结构与维护成本（REK 的运营侧经验）

<a id="lab-d24"></a>

### 推荐做什么
- **共同测试**　先约定力矩和速度上限、停稳判据与最长响应时间。在同一仿真初态下对照正常动作与失衡扰动，记录限幅、跌倒保护接管和停机时刻。
- **分支测试**　自主分支复测不同接触扰动下的保护切换。遥操作分支在回放中中断指令流，恢复时先送入过期帧，再送入新帧，核查重新授权前是否出现误动作。
- **研究对照**　遥操作分支在仿真中使用相同丢包序列，对比超时后立即制动与平滑停稳的关节峰值速度和失稳率。

### 推荐读什么
- [SafeFall](../wiki/entities/paper-hrl-stack-41-safefall.md) — 人形跌倒保护控制
- [REK](../wiki/entities/rek.md) — 全接触格斗的安全监控与硬件运营
- [Unitree G1](../wiki/entities/unitree-g1.md) — 主力格斗平台的硬件边界
- [Query：奖励设计指南](../wiki/queries/reward-design-guide.md) — 安全项进 reward 的做法

### 学完输出什么
- **T3 仿真**　提交正常与异常回放，报告限幅后的越界次数、接管延迟及从触发到停稳的时间。越界、保护漏触发或停稳超时均判失败。遥操作还须确认过期指令执行次数及未授权恢复次数均为零。
- **T4 实测（选做）**　仿真通过后，在隔离的无接触台架上复测限幅、接管与停机，记录控制器版本、支撑保护和实测响应时间。台架结果只覆盖受测部件和工况。

---

## Stage 5 进阶方向

### 前置知识
- 任一分支通过 Stage 4 仿真验收即可

**方向 A：动作类人度评测**
- 拳击是类人度差距最大的动态行为之一：用统一评测协议量化"像不像人"，反哺技能流形与 reward 设计
- 关键词：[Towards Motion Turing Test](../wiki/entities/paper-notebook-towards-motion-turing-test.md)

**方向 B：快速运动物体交互的体育谱系**
- 从对人（拳击）到对物（羽毛球、乒乓球、足球）：共享"步法 + 时机 + 全身发力"的方法论
- 关键词：[人形羽毛球全身控制](../wiki/entities/paper-notebook-humanoid-whole-body-badminton-via-multi-stage-re.md)、[LHBS 类人羽毛球](../wiki/entities/paper-notebook-learning-human-like-badminton-skills-for-humanoi.md)、[ETH ANYmal 四足羽毛球（Science Robotics）](../wiki/entities/paper-coordinated-badminton-skills-anymal.md)、[人形足球纵深路线](depth-humanoid-soccer.md)

**方向 C：赛事与产业**
- 自主拳击与 VR 格斗联赛的产品化：售票赛事、机器人租赁与中美并行的格斗联赛叙事
- 关键词：[REK](../wiki/entities/rek.md)、[URKL](../wiki/entities/urkl.md)、[Unitree G1](../wiki/entities/unitree-g1.md)

---

## 快速入口汇总

| 阶段 | 核心问题 | 知识页入口 |
|------|---------|-----------|
| Stage 0 | 自主与遥操作分支 | [RoboStriker](../wiki/entities/paper-notebook-robostriker.md) · [遥操作映射](depth-teleoperation.md) |
| Stage 1 | 自主 · 跟踪基座 | [Whole-Body Tracking Pipeline](../wiki/concepts/whole-body-tracking-pipeline.md) |
| Stage 2 | 自主 · 技能潜空间 | [ASE](../wiki/methods/ase.md) |
| Stage 3 | 自主 · 对抗自博弈 | [SMPLOlympics](../wiki/entities/smplolympics.md) |
| Stage 4 | 两支共用的安全验收 | [SafeFall](../wiki/entities/paper-hrl-stack-41-safefall.md) |
| Stage 5 | 进阶方向 | [Towards Motion Turing Test](../wiki/entities/paper-notebook-towards-motion-turing-test.md) |

## 和其他页面的关系

- 完整成长路线参考：[主路线：运动控制 → 物理智能全栈成长路线](motion-control.md)
- 相关纵深路线（按主题邻近，完整目录见 [路线总览](motion-control.md#depth-optional-index)）：
  - [BFM](depth-bfm.md) — 跟踪与潜空间技能先验
  - [动作重定向](depth-motion-retargeting.md) — MoCap/拳击动作折到本体
  - [人形足球](depth-humanoid-soccer.md) — 另一类对抗全身任务
  - [遥操作](depth-teleoperation.md) — VR 全接触格斗的采集/对打入口
- 关联知识页：
  - [RoboStriker](../wiki/entities/paper-notebook-robostriker.md)
  - [REK](../wiki/entities/rek.md)
  - [SMPLOlympics](../wiki/entities/smplolympics.md)
  - [Whole-Body Tracking Pipeline](../wiki/concepts/whole-body-tracking-pipeline.md)
  - [MARL](../wiki/methods/marl.md)

## 参考来源

- [RoboStriker](https://arxiv.org/html/2601.22517v1)（arXiv:2601.22517v1，§3.3、表 2、附录 A/B）— 跟踪 → 潜空间 → LS-NFSP 的分层做法；原始电机空间是性能较差的对照，并非不可训练，先验/蒸馏与经验稳定性也不替代约束验证
- [REK 官网](https://rek.com/) — VR 遥操作全接触格斗联赛
- [SMPLOlympics](https://arxiv.org/abs/2407.00187)（arXiv:2407.00187）— 拳击/击剑交替自博弈基线
- Bansal et al., *Emergent Complexity via Multi-Agent Competition* (2017, arXiv:1710.03748) — MuJoCo 人形对抗自博弈起点
- [Towards Motion Turing Test](https://arxiv.org/abs/2603.06181) — 拳击类动态行为类人度差距
