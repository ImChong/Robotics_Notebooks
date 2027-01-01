# 人形足球（Humanoid Soccer）

**首屏导读**：

- **为谁**：想让人形机器人追球、射门、打整场比赛的人。
- **路径**：Stage 0–5 · RoboCup 全景 → 全向行走与跌倒恢复 → 机载感知 → 踢球技能课程 RL → 多机战术 → 进阶方向。
- **动手入口**　有带时间戳的球场观测和自定位记录，先做 [球速与重捕获回放](#lab-d17)。接入追球和射门前再补 Stage 1。
- **纵深路线**：[运动控制主路线](motion-control.md)的一条分支。

## 按目标选读

<a id="study-guide"></a>

- **起步**　拿到相机标定、曝光时间和机身位姿齐全的球场记录，先读[目标检测](../wiki/methods/object-detection.md)。用转头观察静止球的片段确认已扣除相机自运动。
- **任务选读**　离线先做[估速与重捕获](#lab-d17)（T2），分别统计误捕与超时。接入追球前补 Stage 1，T3 仿真中对过期位置出脚一次就判失败。
- **研究复现**　从逐帧检测到[视觉驱动的反应式技能](../wiki/entities/paper-hrl-stack-26-learning-vision-driven-reactive-socc.md)。冻结踢球策略，对同一批遮挡和变向轨迹比较位置保持与匀速外推，位置误差改善会提高射门命中率吗？
- **带回主线**　将相机到球场的坐标变换、估速误差和一次误捕的时间线交回 [M09](motion-control.md#module-m09)。

## 路线一览

```mermaid
flowchart LR
  S0["<b>Stage 0</b><br/>全景与前置<br/><em>RoboCup · 感知×决策×运动耦合</em>"]
  S1["<b>Stage 1</b><br/>运动基座<br/><em>参数化全向行走 / 跌倒恢复</em>"]
  S2["<b>Stage 2</b><br/>机载感知<br/><em>球/球门/对手检测 · 自定位</em>"]
  S3["<b>Stage 3</b><br/>单机技能<br/><em>追球–对齐–射门 课程 RL</em>"]
  S4["<b>Stage 4</b><br/>多机战术<br/><em>角色分配 / 编队 / 低带宽群控</em>"]
  S5["<b>Stage 5</b><br/>进阶方向<br/><em>整队系统 / 端到端 / 体育谱系</em>"]

  S0 --> S1 --> S2 --> S3 --> S4 --> S5
  Log["已标定的球场记录"] -->|离线回放| S2
  S1 -->|闭环所需运动基座| S3

  classDef stage fill:#14321f,stroke:#27ae60,stroke-width:2px,color:#fff
  class S0,S1,S2,S3,S4,S5,Log stage
```

## 这条路径怎么用

- 目标读者是已经能在仿真里训练 locomotion 策略、想把感知、单机技能与多机战术在**同一个比赛任务**里串起来的人
- 核心心智模型：人形足球不是"会走路 + 会踢球"的简单叠加——球在滚、对手在动、通信在限流，**感知–决策–运动必须在同一个闭环里实时协同**，任何一层的延迟或误差都会被比赛放大
- 每个阶段都有前置知识、核心问题、推荐做什么、推荐读什么、学完输出什么

**和主路线的关系：**
- 本路线是主路线 L5（RL / IL）之后偏"综合竞技任务"的应用方向：下身基座依赖 [RL 纵深](depth-rl-locomotion.md)，闭环射门是感知 in-the-loop 的技能学习，与 [感知越障纵深](depth-perceptive-locomotion.md) 同属"感知进策略"谱系
- 单机对抗与自博弈训练在 [人形拳击纵深](depth-humanoid-boxing.md) 展开，本路线聚焦"对球的技能 + 对队友的协作"
- 视觉检测选型等感知工程细节可在 [导航纵深](depth-navigation.md) Stage 0–1 补齐

---

## Stage 0 全景与前置：RoboCup 与感知–决策–运动耦合

**先建立问题意识：为什么足球被当作衡量人形自主能力的综合基准，难点分布在哪几层。**

### 前置知识
- 主路线 [L5.1（RL 基础）](motion-control.md#l5-1-rl-basics)水平；[RL 纵深](depth-rl-locomotion.md) Stage 0–2 能在仿真里训练 locomotion 策略
- 对 [强化学习](../wiki/methods/reinforcement-learning.md) 与 [模仿学习](../wiki/methods/imitation-learning.md) 的范式差异有使用级直觉

### 核心问题
- 足球任务的五层挑战：动态感知定位、闭环踢球、参数化全向行走、复杂地面稳定性、多机协作（详见任务页）
- RoboCup 各联赛（Kid/Adult-Size、SPL）的规则约束如何反过来塑造技术路线
- RL 端到端、分层状态机 + 技能库、多机战术三条主流路线各解决什么问题

### 推荐做什么
- 读任务页把五层挑战与三条技术路线过一遍，画一张"感知 / 单机技能 / 战术"分层地图
- 看一场 RoboCup Adult-Size 决赛录像，按分层地图标注每次失误发生在哪一层

### 推荐读什么
- [Humanoid Soccer 任务页](../wiki/tasks/humanoid-soccer.md) — 本路线的任务地图与技术路线总入口
- [Locomotion 任务页](../wiki/tasks/locomotion.md) 与 [人形多机协调](../wiki/concepts/humanoid-multi-robot-coordination.md)
- [Booster RoboCup Demo](../wiki/entities/booster-robocup-demo.md) — 一个完整比赛软件栈长什么样

### 学完输出什么
- 能解释足球为什么比单项 locomotion / 射门难，难在哪一层
- 拿到一个新系统能判断它属于 RL 端到端、分层状态机还是战术层工作

---

## Stage 1 运动基座：参数化全向行走与跌倒恢复

**比赛要求在任意时刻改变速度、频率和航向，还要在碰撞后爬起来继续踢。**

### 前置知识
- Stage 0 内容
- [RL 纵深](depth-rl-locomotion.md) Stage 2 水平：跑通过一个四足/人形 locomotion 训练管线

### 核心问题
- 参数化全向行走：速度/航向/步频命令空间怎么设计，才能支撑防守、截球与过人
- 草坪/人工草皮的不平整地面与对抗碰撞下的鲁棒性课程
- 跌倒恢复（get-up）与行走策略的切换：状态机切换还是统一策略
- 平台选型：Booster T1/K1 与 Unitree G1 的足球生态差异

### 推荐做什么
- 用 [HTWK-Gym](../wiki/methods/htwk-gym.md) 类框架训练一个参数化全向行走策略，测试急停、横移与原地转向
- 给行走策略加推搡与碰撞扰动课程，记录失稳恢复率的变化

### 推荐读什么
- [HTWK-Gym](../wiki/methods/htwk-gym.md) — Booster T1/K1 平台的足球专项 RL 框架
- [Balance Recovery 任务页](../wiki/tasks/balance-recovery.md) — 跌倒恢复谱系
- [Unitree G1](../wiki/entities/unitree-g1.md) — 足球科研的主力平台之一
- [WBC vs RL 对比](../wiki/comparisons/wbc-vs-rl.md) — 运动基座两条路线的取舍

### 学完输出什么
- 一个能在标定范围内跟踪速度和航向、在仿真扰动后尝试恢复的行走基座。记录越界指令的拒收和恢复失败次数。
- 能说清"足球用的行走"与"通用 locomotion"在命令空间与课程设计上的差异

---

## Stage 2 机载感知：球、球门、对手与自定位

**机器人必须在快速移动中识别高速滚动的球并实时更新自身位姿——感知是所有上层技能的输入。**

### 前置知识
- 离线回放需要相机标定与曝光时刻的机器人位姿。在线运行需要 Stage 1 的运动基座
- 深度学习目标检测的基本概念

### 核心问题
- 球/球门/边线/对手检测的模型选型：精度、时延与机载算力的三角权衡
- 头部关节协同的广域搜索策略：看哪里、什么时候看
- 机载定位：视觉特征 + 里程计怎么在无外部定位的场地里稳住位姿
- 感知噪声怎么建模进训练，避免 sim2real 时策略被真实检测抖动打崩

### 推荐做什么
- 在机载算力约束下跑通一个球检测模型（YOLO 系或 RF-DETR），测出端到端时延
- 录一段真实球滚动视频，对比检测结果与训练时的噪声假设差多少

<a id="lab-d17"></a>

### 球被挡住后，何时可以继续追

**T2 估速**　用仿真记录保留球心轨迹真值。先取贴地滚动片段，用标定和[曝光时刻的位姿](motion-control.md#module-m09)将检测框中的球心射线与球心高度平面相交，得到球场系位置。先让机器人转头看静止球，估计球速应接近零。再让球滚动，用相邻两次有效位置之差除以曝光时间差，拒绝重复或倒序时间戳。若横向坐标在 0.05 秒内从 1.00 m 变为 1.10 m，横向速度应为 +2 m/s。

1. **遮挡**　固定同一批轨迹，分别遮掉 0.1 秒和 0.5 秒的检测。比较保持最后位置和按末次速度匀速外推。匀速 2 m/s 的球在 0.5 秒里走 1 m，另加遮挡中变向的反例。记录末次观测年龄，达到预设期限就切回搜球并禁止出脚。过期后仍可在离线评分中保留预测值。
2. **重捕获**　加入外观相近的干扰物。用预测位置附近的候选更新短时跟踪，长时间丢失后重新搜索。连续 3 帧通过外观和运动一致性检查才确认。自定位失效时先做[定位恢复](depth-navigation.md#lab-d11)，清除旧球场位置并重新观测。

**验收**　按遮挡时长和是否变向分组，用真值计算可见段速度向量的均方根误差和遮挡末端的位置误差。以球再次可见为起点，1 秒内首次确认真球记成功，错认干扰物记误捕，未确认记超时。三项各除以全部重现事件数，另报成功事件的重捕时间。阈值先在调试片段上确定，真值只用于评分。

**T3 闭环**　固定 Stage 3 的踢球策略和开球状态，分别接入两种跟踪器，复测追球到位率、射门命中率和过期观测触发的出脚次数。最后一项应为零。提交一次错误追踪或安全弃踢的时间线。

### 推荐读什么
- [Object Detection](../wiki/methods/object-detection.md) — 检测方法谱系
- [LibreYOLO26](../wiki/entities/libreyolo26.md) — 选 n/m/其他检测器在相同球场留出图像比较漏检、误检与完整机载延时；COCO/T4 作者结果不是足球实测，模型权重许可证需独立核对。
- [Query：目标检测模型选型](../wiki/queries/object-detection-model-selection.md) 与 [Query：感知 backbone 选型](../wiki/queries/perception-backbone-selection.md)
- [Vision-Driven Reactive Soccer](../wiki/entities/paper-hrl-stack-26-learning-vision-driven-reactive-socc.md) — 视觉驱动反应式足球技能
- [Booster RoboCup Demo](../wiki/entities/booster-robocup-demo.md) — YOLOv8 感知在整队系统里的位置

### 学完输出什么
- 一条满足时延预算的机载检测 + 定位管线
- 一份"感知噪声 → 训练域随机化参数"的对照表

---

## Stage 3 单机技能：追球、对齐与射门的课程 RL

**本路线的主战场：把"追上球、对齐球、把球踢向目标"学成一个闭环技能并迁移到真机。**

### 前置知识
- Stage 1–2 内容
- [模仿学习纵深](depth-imitation-learning.md) Stage 0–2 与 Stage 4 水平（知道参考动作经重定向与对抗技能学习进入 RL）

### 核心问题
- 闭环踢球 vs 预设轨迹踢球：接近过程中球在动，出脚时机与力度怎么在线修正
- 两条代表路线的取舍：PAiD 的"运动跟踪 → 感知融合 → 物理对齐"渐进融合，与 RoboNaldo 的"单条人类参考 scaffold + 三阶段课程"
- 教师–学生蒸馏：教师用真值状态、学生只用含噪感知，哪些信息可以蒸、哪些必须重学
- 射门精度与球速怎么进 reward 而不牺牲步态稳定

### 推荐做什么
- 复现一条踢球课程：先真值状态学定向踢球，再蒸馏到只用机载感知的学生策略
- 逐项消融：去掉运动参考、去掉噪声建模、去掉课程分段，记录哪个环节掉点最狠

### 推荐读什么
- [Query：人形足球技能学习方法选型](../wiki/queries/humanoid-soccer-skill-learning-method-selection.md) — PAiD vs RoboNaldo 选型总入口
- [PAiD Framework](../wiki/methods/paid-framework.md) 与 [Learning Soccer Skills for Humanoid Robots](../wiki/entities/paper-notebook-learning-soccer-skills-for-humanoid-robots.md) — 渐进感知–动作融合，G1 真机 91.3% 踢球成功率
- [RoboNaldo](../wiki/entities/paper-robonaldo-humanoid-soccer-shooting.md) — 亚米级定点射门与 13 m/s 级触球球速
- [Learning Agile Striker Skills](../wiki/entities/paper-notebook-learning-agile-striker-skills-for-humanoid-socce.md) — 四阶段教师–学生蒸馏
- [Query：奖励设计指南](../wiki/queries/reward-design-guide.md)

### 学完输出什么
- 一个能在仿真里完成"追球 → 对齐 → 定向射门"的闭环技能，含教师–学生蒸馏版本
- 对"渐进融合"与"参考 scaffold 课程"两条路线的成本收益判断

---

## Stage 4 多机战术：角色分配、编队与低带宽群控

**单机会射门只解决一半问题：谁去踢、谁留守、如何避免工友扎堆，是战术层的正交能力。**

### 前置知识
- Stage 3 内容
- 多智能体 RL 的基本概念（CTDE、通信约束）

### 核心问题
- 集中式行为管理（behavior planner 分配角色）与去中心化 swarm（ACO 角色 + flocking 编队）的边界
- RoboCup 通信配额持续收紧下，极低带宽协调（市场拍卖、预测替代通信）怎么做
- 学习式 MARL 与规则式战术的组合：哪些层适合学、哪些层适合写
- 战术层与单机技能层的接口：给技能层下发什么粒度的命令

### 推荐做什么
- 在仿真里搭一个 2v2 对抗：先用规则式角色分配跑基线，再换成去中心化角色协商，对比进球与扎堆率
- 读 ARTEMIS 的 behavior planner 结构，画出"感知 → 战术 → 技能"的信息流图

### 推荐读什么
- [人形多机协调](../wiki/concepts/humanoid-multi-robot-coordination.md) — 群控范式总览
- [ARTEMIS 冠军系统](../wiki/entities/paper-notebook-a-hierarchical-model-based-system-for-high-perfo.md) — 集中式战术层，RoboCup 2024 Adult-Size 冠军
- [Swarm Intelligence 人形足球](../wiki/entities/paper-humanoid-soccer-swarm-intelligence.md) — 去中心化 4v4 对照
- [MARL](../wiki/methods/marl.md) 与 [CTDE vs 去中心化 MARL](../wiki/comparisons/ctde-vs-decentralized-marl.md)
- [SPL 极低带宽协调](https://arxiv.org/abs/2401.15026)

### 学完输出什么
- 一个 2v2 仿真对抗里可运行的角色分配 + 编队方案
- 能说清集中式 / 去中心化 / 拍卖三种群控在通信预算轴上的适用区间

---

## Stage 5 进阶方向

### 前置知识
- Stage 4 内容

**方向 A：整队系统栈与赛事工程**
- 把感知、技能、战术、通信串成能打完整场比赛的工程系统，处理裁判信号、换人与异常恢复
- 关键词：[Booster RoboCup Demo](../wiki/entities/booster-robocup-demo.md)、[ARTEMIS](../wiki/entities/paper-notebook-a-hierarchical-model-based-system-for-high-perfo.md)

**方向 B：端到端与生成式路线**
- 从分层管线走向端到端：扩散模型直接从比赛录像学"感知 → 动作"
- 关键词：[SoccerDiffusion](../wiki/entities/paper-notebook-soccerdiffusion-toward-learning-end-to-end-human.md)、[HumanoidArena](../wiki/entities/paper-humanoidarena.md)（Football 任务）

**方向 C：仿真体育基准与对抗训练**
- 在统一仿真人形上做足球 1v1/2v2 与交替自博弈，对照 PPO / AMP / PULSE 基线
- 关键词：[SMPLOlympics](../wiki/entities/smplolympics.md)、[人形拳击纵深路线](depth-humanoid-boxing.md)（对抗自博弈的展开版）

**方向 D：竞技体育技能谱系**
- 足球之外的快速运动物体交互：羽毛球、乒乓球、网球共享"步法 + 击球时机"的方法论
- 关键词：[人形羽毛球全身控制](../wiki/entities/paper-notebook-humanoid-whole-body-badminton-via-multi-stage-re.md)、[PhysicsPingPong](../wiki/methods/table-tennis-strategy-skill-learning.md)、[AdaPT](../wiki/entities/paper-adapt.md)（人形网球自适应规划–跟踪，转播视频/MoCap 风格数据 + MVAE 对拉规划，G1 与 Atom P3 真机，GitHub 已开源发球跟踪训练）

---

## 快速入口汇总

| 阶段 | 核心问题 | 知识页入口 |
|------|---------|-----------|
| Stage 0 | 任务全景与耦合 | [Humanoid Soccer 任务页](../wiki/tasks/humanoid-soccer.md) |
| Stage 1 | 运动基座 | [HTWK-Gym](../wiki/methods/htwk-gym.md) |
| Stage 2 | 机载感知 | [目标检测模型选型](../wiki/queries/object-detection-model-selection.md) |
| Stage 3 | 单机踢球技能 | [足球技能学习方法选型](../wiki/queries/humanoid-soccer-skill-learning-method-selection.md) |
| Stage 4 | 多机战术 | [人形多机协调](../wiki/concepts/humanoid-multi-robot-coordination.md) |
| Stage 5 | 进阶方向 | [SMPLOlympics](../wiki/entities/smplolympics.md) |

## 和其他页面的关系

- 完整成长路线参考：[主路线：运动控制 → 物理智能全栈成长路线](motion-control.md)
- 相关纵深路线（按主题邻近，完整目录见 [路线总览](motion-control.md#depth-optional-index)）：
  - [RL 运动控制](depth-rl-locomotion.md) — 全向行走与踢球技能的训练底座
  - [感知越障](depth-perceptive-locomotion.md) — 追球时的地形与视觉
  - [群控展演](depth-humanoid-swarm-performance.md) — 多机协调的另一条产品线
  - [双/多机器人协作](depth-multi-robot-collaboration.md) — 多机闭链操作、去中心化通信与任务分配通用纵深
  - [人形拳击](depth-humanoid-boxing.md) — 对抗全身技能的邻接场景
- 关联知识页：
  - [Humanoid Soccer 任务页](../wiki/tasks/humanoid-soccer.md)
  - [人形多机协调](../wiki/concepts/humanoid-multi-robot-coordination.md)
  - [PAiD Framework](../wiki/methods/paid-framework.md)
  - [HTWK-Gym](../wiki/methods/htwk-gym.md)
  - [MARL](../wiki/methods/marl.md)

## 参考来源

- [Humanoid Soccer 任务页](../wiki/tasks/humanoid-soccer.md) 与 [人形多机协调](../wiki/concepts/humanoid-multi-robot-coordination.md)
- 首届 RoboCup（Nagoya, 1997）— 人形足球方向的赛事起点；RoboCup 2050 目标为整队人形对阵人类世界杯冠军
- "RoboNaldo" (arXiv:2606.11092) — 射门课程 RL 代表
- [PAiD / Learning Soccer Skills for Humanoid Robots](../wiki/entities/paper-notebook-learning-soccer-skills-for-humanoid-robots.md) — 渐进感知–动作融合代表
- [ARTEMIS](../wiki/entities/paper-notebook-a-hierarchical-model-based-system-for-high-perfo.md) (arXiv:2512.09431) — RoboCup 2024 Adult-Size 冠军系统
