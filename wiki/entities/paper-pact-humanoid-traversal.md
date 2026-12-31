---
type: entity
project_id: pact-humanoid-traversal
tags: [paper, humanoid, perceptive-locomotion, contact-planning, motion-generation, teacher-student, dagger, ppo, sim2real, unitree-g1, kaist]
status: complete
updated: 2026-12-31
arxiv: "2612.44993"
project: https://yoontaecho.github.io/pact/
summary: "PACT 用 10 条共 2.4 分钟的示范产生 210 个场景参考；接触序列组合与方向场路径、定时和全身 IK 解耦，每类任务蒸馏机载深度学生；六栏仿真 98.6%，G1 三类各 5/5 真机；无公开算法代码。"
sources:
  - ../../sources/papers/pact_arxiv_2612_44993.md
  - ../../sources/sites/pact.md
original:
  - ../../sources/papers/pact_arxiv_2612_44993.md
related:
  - ./paper-ladderman-humanoid-perceptive-ladder-climbing.md
  - ./paper-hrl-stack-03-omniretarget.md
  - ./paper-hrl-stack-22-perceptive-humanoid-parkour.md
  - ../tasks/stair-obstacle-perceptive-locomotion.md
  - ../methods/teacher-student-dagger-training.md
---

# PACT：接触与路径组合的人形感知式全身穿越

## 一句话定义

把少量场景专属示范拆成可组合的接触顺序和根、双手、双足的局部运动路径，用生成参考训练特权教师，再蒸馏不依赖参考动作的机载感知学生。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| PACT | Path and Contact for Traversal | 接触计划和方向场路径生成框架 |
| IK | Inverse Kinematics | 从末端目标求根位姿及关节角 |
| PTv3 | Point Transformer V3 | 局部体素几何编码器的基础架构 |
| DAgger | Dataset Aggregation | 用教师动作监督学生自采状态 |
| PPO | Proximal Policy Optimization | 教师跟踪和学生进一步任务优化 |

## 为什么重要

- 人形翻窗或爬梯不仅要找落足点，还要满足手足接触、肢体避碰和全身可达性。固定参考重定向难以增加新的接触步骤。
- PACT 把适合跨场景复用的接触语义、局部运动几何与随场景变化的全身关节轨迹分离，是少样本数据生成而不是通用动作大模型。
- 训练与部署信息严格分离：生成阶段需要语义标注与完整几何；真机 student 不需要这些训练期参考。

## 核心信息

| 项 | 内容 |
|---|---|
| 机构 | 韩国科学技术院（KAIST） |
| 作者 | Yoontae Cho、Junhyek Han（共同一作）、Beomjoon Kim（通讯作者） |
| 论文 | arXiv:2612.44993v1，2026-12-28 |
| 平台 | Unitree G1，机载双目深度与本体感知 |
| 数据 | 10 条示范共 2.4 min；分别生成 60 栏、60 窗、90 梯参考 |
| 策略 | 每类场景单独训练 teacher/student，DAgger + PPO |
| 公开状态 | 论文和官方演示页公开；算法训练、推理、真机代码与权重未见公开入口 |

## 核心原理

1. **接触计划。** 接触由末端、场景部件、部件上的接触点组成。去掉位置的支撑模式描述末端接触哪类部件；组合示范短序列，固定预算分支定界选择，再以凸优化联合放置接触点。接触顺序本身没有持续时间。
2. **五路径生成。** 方向场在查询点接收局部体素（各轴 ±1.5 m）、接触和路径端点、末端标识，PTv3 编码几何并预测方向。训练对非地面部件各轴最多平移 5 cm 并变形轨迹；5 cm 弧长采样、带扰动多步展开 Huber 监督。预测沿方向场积分，接近目标时补入指向终点的方向。
3. **定时与全身 IK。** 转换时长按最长摆动路径的长度除以名义速度，再裁剪到允许区间；每个支撑组固定驻留。根与跨多个转换的自由手只提供空间路径，IK 决定进度。先逐帧找末端可达的根位姿，再联合求解所有帧根及关节角，低碰撞权重和完整碰撞权重两遍优化。
4. **训练与部署。** 在生成场景-参考对上用特权教师学习跟踪，以 DAgger 模仿训练学生，再用 PPO 弥补因观测差异带来的性能落差。真机输入双目 Fast-FoundationStereo 深度、本体状态及人工走停指令（梯子另有上/下指令）。

## 流程总览

```mermaid
flowchart TB
  demos["带接触标签的少量示范"]
  scenes["新场景几何、部件类型、起终点"]
  plan["组合短接触模式、分支定界、凸优化落点"]
  field["学习几何条件方向场"]
  paths["生成根、双手、双足空间路径"]
  timing["按路径长度定时与支撑驻留"]
  ref["两阶段全身 IK 生成参考"]
  teacher["仿真特权 teacher 跟踪训练"]
  student["DAgger + PPO 感知 student"]
  obs["真机深度、本体、走停和梯向指令"]
  out["G1 执行全身穿越"]
  demos --> plan
  demos --> field
  scenes --> plan
  scenes --> field
  plan --> paths
  field --> paths
  paths --> timing --> ref --> teacher --> student
  scenes --> ref
  obs --> student --> out
```

图据论文 §III、Fig. 3–6；部署只运行 student，图中训练链不在真机循环内。

## 源码运行时序图

**不适用。** 作者网站仓库仅含项目展示页面及媒体；截至 2026-12-31 未找到公开可运行的 PACT 训练或部署源码，不能把论文流程冒充源码调用时序。

## 评测

表 I：未见仿真布局学生成功率（%，三种训练种子的均值 ± 标准差；任务成功还要求最终直立到达目标）。

| 方法 | 栏数 1–6 | 两栏高度/间距 | 窗 | 梯 |
|---|---:|---:|---:|---:|
| Demo-only | 8.0±1.1 | 10.3±3.8 | 13.4±12.1 | 8.0±1.3 |
| MGMT | 10.5±5.0 | 1.2±1.5 | 98.7±0.3 | 0.7±0.6 |
| OmniRetarget | 35.5±7.9 | 68.8±2.7 | 95.5±5.2 | 44.4±3.4 |
| PACT | 98.8±0.6 | 99.0±0.3 | 98.2±1.1 | 73.0±6.0 |

- 6 栏全部清越 98.6% vs OmniRetarget 8.9%；2 栏间距 40–110 cm，每个测试间距至少 98.7%。梯坡 ≥75° 为 79.5% vs 29.9%。窗任务 MGMT 略优，不能宣称全项第一。
- 表 II：PACT 训练参考 60/60 栏、60/60 窗、90/90 梯均成功，teacher 栏/窗均 100%，梯 93.0±7.9%。§IV-D 挑战延长梯目标（最高第九级），两阶段定时参考成功 60/60、90/90；同时学习路径与时间的直接模型仅 15/60、33/90，teacher 在梯分别 80.7±11.1% 与 24.8±1.7%。不同实验口径不要混加。
- 真机：每类一个布局独立 5/5，合计 15/15；三栏、翻窗、爬到第三级后返回地面。未见四栏等其他官网视频的重复试验统计。试验不表示无人工指令、自主导航或任意布局可靠性。

## 与其他工作对比

- 同一批少量示范下，与 OmniRetarget 的分项比较显示，PACT 的优势集中在可扩展栏数和未见梯坡。翻窗成绩应单独读，MGMT 在该项略高。
- 与同时学习路径和时序的消融对照时，分别记录运动学参考能否生成以及教师策略能否跟踪。表 I 的学生成功率按未见布局统计，适合判断生成参考的训练价值。

## 结论

少样本时，与其联合拟合完整动作和时间，不如先把接触语义、空间路径与时序分开，再训练物理闭环执行器。

- 比较参考生成时，固定 10 条示范与三种随机种子，报告各类未见几何成绩，而非单个平均值。
- 重点检查额外步数、接触次序与运动时序，不只检查末端位置误差。
- 将运动学参考成功率、teacher 跟踪与 student 成功率分开记录；参考生成不保证动力学可行。
- 实机证据按布局、人工指令、试验次数和最终站稳判据记录；五次成功不能外推开放场景可靠性。
- 与单条示范重定向的主要差异在可增长的接触序列，而非仅替换关节姿态表示。

## 局限与工程实践

- 依赖已有示范接触模式、程序化场景生成、部件类型标签及标注；无法发现未示范的新接触策略。
- 方向场不保证无碰撞，运动学 IK 也不是动力学安全证明；物理训练之后的表现仍需逐条件验证。
- 论文未披露可复现所需完整超参、策略频率、部署接口或训练硬件细节；没有算法源码、学生权重和示范数据发布入口。本文没有独立运行实验。
- 仅作研究选型：可先利用已有仿真参考，分别验证接触序列合法性、几何可达、闭环执行成功率；不把展示录像替代实机验收。

## 关联页面

- [LadderMan](./paper-ladderman-humanoid-perceptive-ladder-climbing.md)：梯子任务单参考自适应和接触目标奖励。
- [OmniRetarget](./paper-hrl-stack-03-omniretarget.md)：保留交互关系的重定向对照。
- [PHP](./paper-hrl-stack-22-perceptive-humanoid-parkour.md)：长程 motion matching 与教师学生。
- [Teacher-Student 与 DAgger 训练](../methods/teacher-student-dagger-training.md)：对照训练期特权教师、学生观测与闭环分布偏移。
- [楼梯与障碍感知 locomotion](../tasks/stair-obstacle-perceptive-locomotion.md)
- [感知越障纵深路线 Stage 3](../../roadmap/depth-perceptive-locomotion.md#stage-3-越障进阶楼梯--离散地形--跑酷)

## 推荐继续阅读

- [PACT 官方项目页](https://yoontaecho.github.io/pact/)
- [arXiv v1 PDF](https://arxiv.org/pdf/2612.44993v1)

## 参考来源

- [PACT 论文归档](../../sources/papers/pact_arxiv_2612_44993.md)
- [PACT 官方项目页归档](../../sources/sites/pact.md)
