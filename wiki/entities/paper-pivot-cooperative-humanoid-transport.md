---
type: entity
project_id: pivot-cooperative-humanoid-transport
tags: [humanoid, loco-manipulation, multi-robot, whole-body-control, george-mason]
status: complete
updated: 2026-12-10
arxiv: "2611.36906"
summary: "PIVOT 用共享载荷坐标系融合两台 Unitree G1 的 RGB 和 LiDAR，并由单一策略联动规划载荷与两台机器人的动作，在受限通道搬运大件物体。"
original: ../../sources/papers/pivot_arxiv_2611_36906.md
sources:
  - ../../sources/papers/pivot_arxiv_2611_36906.md
---

# PIVOT：狭窄空间中的双人形机器人协同移动操作 / Learning Cooperative Humanoid Loco-Manipulation in Confined Spaces

## 一句话定义

PIVOT 让两台人形机器人以手中共同搬运的物体为参考，合并机载观测，再一起决定怎样转动载荷、侧身或降低身体通过狭窄通道。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| WBC | Whole-Body Control | 每台机器人本地跟踪骨盆和手部目标 |
| LiDAR | Light Detection and Ranging | 提供通道表面的度量距离 |
| VR | Virtual Reality | 两名操作者共同搬运的示范采集环境 |
| DAgger | Dataset Aggregation | 学生访问状态，特权教师补动作标签 |
| PPO | Proximal Policy Optimization | 训练拥有仿真特权状态的教师 |

## 为什么重要

当载荷把两台机器人机械耦合，单独为每台机器人找可行路径，并不保证四只手的目标相容，或两人的身体能同时过角。载荷还会遮挡视线。PIVOT 用同一坐标系与动作表示处理这两个问题，特别适合对照固定队形的在线规划器。

## 核心原理

- **统一动作接口（§2.1）：** 每一步输出载荷相对当前载荷系的未来位姿，以及两台机器人各自在抓持坐标系下的骨盆位姿。每个位姿以 3 维平移和 6 维连续旋转表示，一共 27 个数，不是 27 个关节指令。四只手的目标由同一载荷轨迹推导。
- **双视角与净空（§2.2）：** 用固定抓持关系、关节运动学和传感器外参对齐两路 RGB 射线和两路点云；短时关键帧补充遮挡区。模型分别估计环境距离场与载荷表面/搬运约束。对每条候选动作块，取所有步中载荷和双机器人对应的最小剩余净空；没有正净空时减速或停止，这不是碰撞安全保证。
- **三阶段训练（§2.3，图 2、4）：** 先用成对 VR 示范的风格奖励和中途重置训练特权 PPO 教师；再以 GR00T N1.6 初始化学生，混合 DAgger 教师标签、物理重放 VR 示范与真机遥操作；最后用学生在仿真中的 rollout 做优势条件化微调，保留示范回放。

```mermaid
flowchart TD
  VR["成对 VR 示范"] --> Teacher["风格先验和中途重置：特权 PPO"]
  Teacher --> Student["DAgger 蒸馏和视觉学生联合训练"]
  VR --> Replay["成功的物理重放"]
  Replay --> Student
  Teleop["真机双机遥操作"] --> Student
  Student --> RL["仿真优势条件化后训练"]
  Sensors["双机 RGB 和 LiDAR"] --> Frame["载荷系对齐与短时记忆"]
  Frame --> Policy["联合预测载荷与两侧骨盆动作块"]
  RL --> Policy
  Policy --> Rank["用整队最小剩余净空选择动作"]
  Rank --> WBC["两台本地 WBC 跟踪手与骨盆目标"]
  WBC --> Sensors
```

## 工程实践

- 论文实验为中央策略 **10 Hz** 重规划、各机 WBC **50 Hz** 跟踪；环境观测来自机载传感器，局部里程计仍用于更新时序记忆及估计任务进度。
- 复现对照应固定底层控制器，分别比较固定队形规划、单视角、无载荷系对齐和完整策略。记录完成、无接触完成及时间，不将三者压成一个分数。
- 当前未查到作者公开的可运行代码、训练数据或权重；流程图来自论文描述，并非对源码执行路径的核验。

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 项目 | 内容 |
|---|---|
| 论文 | PIVOT: Learning Cooperative Humanoid Loco-Manipulation in Confined Spaces |
| 作者 | Amir Hossain Raj、Dibyendu Das、Harsh Rangwala、Xuesu Xiao |
| 机构 | 乔治梅森大学（George Mason University） |
| 版本 | 2026-11-27，arXiv:2611.36906v1 |
| 平台 | Isaac Lab；两台 Unitree G1 各装一套 RGB 相机与 LiDAR |

## 实验与评测

完成指载荷到达目标且两台机器人保持直立；无接触完成另要求载荷和任一机器人均未触碰环境。

## 基线对比与消融

| 试验（作者报告） | PIVOT | 对照 |
|---|---|---|
| 仿真，留出布局和载荷、七类通道，图 6 | 完成 91.5%，无接触完成 83.6% | 最强基线 Planner：76.4%、61.7% |
| 仿真，最窄难度档，图 9 | 无接触完成 69.6% | 不对齐双视角 47.6%；去掉净空排序 58.7%；机器人空间动作 26.9% |
| 两台 G1 真机，每方案 20 回合，图 7 | 完成 16/20，无接触完成 9/20，平均完成时间 48 秒 | 专家双机遥操作 18/20、12/20、95 秒 |

教师消融中，在直角弯、S 弯、低净空三种紧通道里，仅用规划重置得到 39%、52%、44%，完整教师为 88%、91%、86%；论文称去掉示范重置的影响比单独去掉风格奖励大。

## 结论

PIVOT 最值得借鉴的是把共同载荷、双方姿势与净空写进同一策略接口，而不是把两台机器人的行走策略简单并列。

- 在狭窄场景，联合动作和几何对齐比单独加第二路观测更值得优先验证。
- 成对示范的价值之一是提供难以探索到的中途队形；做消融时应单独关闭重置与风格奖励。
- 真机中策略更快完成，但专家遥操作的两项成功率都更高；不要把仿真优势外推为真机胜过人类。

## 局限与风险

固定四手抓持是对齐与动作推导的前提；自由滑移、途中换抓、动态障碍和更大队伍不在验证范围。中央同步、标定漂移及动作超时值得单独测量；20 回合真机评估不支持估计生产环境可靠性。正文提到的补充材料未能核实，不据此补写训练参数或数据分布。

## 关联页面

- [移动操作](../tasks/loco-manipulation.md)：从单机全身协调扩展到双机共载。
- [教师学生与 DAgger 训练](../methods/teacher-student-dagger-training.md)：解释特权标签与学生在线访问状态。
- [全身动作跟踪](../methods/whole-body-motion-tracking.md)：区分高层载荷轨迹与本地跟踪。
- [VIRAL](paper-viral-humanoid-visual-sim2real.md)：单机视觉 Sim2Real 的对照。

## 参考来源

- [PIVOT arXiv v1 全文归档](../../sources/papers/pivot_arxiv_2611_36906.md)

## 推荐继续阅读

- [PIVOT 原文 §2–3：载荷参考系、训练阶段与真机对照](https://arxiv.org/html/2611.36906v1)
