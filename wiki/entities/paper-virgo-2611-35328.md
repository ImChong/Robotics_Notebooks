---
type: entity
project_id: virgo-visuomotor-humanoid-interaction
arxiv: "2611.35328"
project: https://virgo-humanoid.github.io/
tags: [paper, humanoid, loco-manipulation, whole-body-control, sim2real, cmu, university-of-glasgow]
status: complete
updated: 2026-12-01
summary: "VIRGO 将分组的特权状态强化学习专家蒸馏为一个按运动参考执行的视觉运动扩散策略，用机载点云与本体观测闭环完成全身交互。"
original:
  - ../../sources/papers/virgo_arxiv_2611_35328.md
sources:
  - ../../sources/papers/virgo_arxiv_2611_35328.md
  - ../../sources/sites/virgo-humanoid.md
related:
  - ../tasks/loco-manipulation.md
  - ../methods/dagger.md
  - ../methods/diffusion-policy.md
  - ./paper-hrl-stack-03-omniretarget.md
  - ./paper-viral-humanoid-visual-sim2real.md
---

# VIRGO：面向人形机器人全身交互的通用视觉运动策略 | A Visuomotor Generalist for Whole-Body Humanoid Interaction

## 一句话定义

从人类示范生成机器人参考，用仿真的特权教师训练单一视觉运动学生，让 G1 在跟踪给定参考时根据机载几何反馈维持接触和完成动作。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| MoCap | Motion Capture | 人体运动捕捉，提供原始运动参考 |
| RL | Reinforcement Learning | 用仿真奖励训练分组动作跟踪专家 |
| PPO | Proximal Policy Optimization | 分组教师使用的策略优化方法 |
| BC | Behavior Cloning | 用教师执行的轨迹提供标称动作标签 |
| DAgger | Dataset Aggregation | 在学生可能实际到达的状态上收集教师动作标签 |
| RGB-D | Red–Green–Blue and Depth | 配准的彩色与深度观测，用来构建前景点云 |

## 核心信息

| 项目 | 信息 |
|---|---|
| 机构 | 卡内基梅隆大学、格拉斯哥大学 |
| 版本 | arXiv:2611.35328v1，2026-11-25 提交 |
| 平台 | Isaac Sim；29 自由度 Unitree G1，RealSense D435i，Jetson Orin NX 16 GB |
| 交互任务 | 动态物体操作、攀爬、坐姿支撑转换 |
| 输入输出 | 相对躯干的运动参考、前景点云与本体状态 → 29 维关节动作 → 关节目标与 PD 控制 |

## 为什么重要

搬箱中失去接触时，准确重现人体姿势仍可能带着空手继续走。VIRGO 把「参考是什么动作」与「眼下接触是否还在」分成不同输入。训练数据来自人类示范及仿真交互，不用遥操作机器人轨迹；这不意味着部署时可以省掉参考、目标感知或起始对齐。

## 核心原理与方法

1. **交互保留重定向。** 用 OmniRetarget 将人体、物体与支撑几何一起重定向为 G1 参考。训练原始参考来自 OMOMO 232 条、AMASS 坐姿 10 条、OmniRetarget 攀爬 20 条；坐姿需另拟合凳面。
2. **分组专家。** 16 个 PPO 教师按物体任务、凳高或攀爬地形分组，在仿真中观察特权状态。奖励由身体跟踪、按任务启用的物体跟踪、可用的接触标注和动作约束组成；学生与教师使用同一关节输出接口。
3. **视觉蒸馏。** PointNet++ 编码分割后的点云，本体观测与短参考视窗分别编码，条件 U-Net 去噪生成动作窗口。BC 分支由教师走，在线 DAgger 混合分支由教师或学生走，两支都由专家给经过的状态标注动作；这不是在真机上在线更新。
4. **零样本执行。** 人类单目视频先估人体运动；动态物体可另估计位姿，再经过与动捕相同的重定向过程。参考对齐初始姿态，机载 RGB-D 经分割及反投影得到点云；冻结策略滚动更新关节目标。附录列出的预测窗口为 8 步，每轮只执行首步。

```mermaid
flowchart TD
  human["人体动捕与交互场景"] --> retarget["交互保留重定向"]
  video["部署侧人类视频"] --> recon["重建人体与动态物体运动"]
  recon --> retarget
  retarget --> experts["仿真：分组特权 PPO 教师"]
  experts --> collect["BC 与在线 DAgger 采集及标注"]
  collect --> student["一个参考条件视觉扩散学生"]
  retarget --> ref["部署参考对齐与短视窗"]
  ref --> inference["冻结学生滚动推理"]
  student --> inference
  sense["机载 RGB-D 前景点云与本体状态"] --> inference
  inference --> joints["关节目标与 PD 执行"]
  joints --> sense
```

## 评测结果

| 范围 | VIRGO | 对照与口径 |
|---|---|---|
| 仿真未见物体交互 | Progress 0.828 | 30 条参考；SONIC 0.365，OmniRetarget 0.269，共享离线 BC 0.259 |
| 仿真未见攀爬 | Progress 0.631 | 7 条参考；SONIC 0.598 |
| 仿真未见坐姿 | Progress 0.557 | 4 条参考；SONIC 0.527；已见坐姿反而是 SONIC 0.711、VIRGO 0.567 |
| G1 真机，MoCap 参考 | 作者报告搬箱 80%、攀爬 100% | 完成参考、未跌倒且维持指定交互；正文未在这两项旁列试验分母 |
| G1 真机，视频参考及场景变化 | 搬箱、搬垃圾桶等演示 | 同一冻结策略；不同物体和起始位姿的演示不是完整泛化成功率 |

Progress 是检测到首个失败前完成的参考比例，**0.828 不是 82.8% 的回合成功率**。位置和旋转误差也只在失败之前统计；未见物体交互中，VIRGO 的位置误差 17.35 cm 高于共享离线 BC 的 13.55 cm，宜和完成进度一起读。

## 与其他方法对比

- [HumiAct](./paper-humiact-2611-37799.md) 对照语言子任务到全身参考的统一生成路线；VIRGO 则从给定运动参考出发，用点云跟踪和纠偏。

- [OmniRetarget](./paper-hrl-stack-03-omniretarget.md) 保留人体与场景的几何关系，是 VIRGO 的上游参考生成方法之一。VIRGO 在重定向后再学习执行期反馈，不把运动学参考直接当控制器。
- [SONIC](./nvidia-sonic.md) 是论文中的通用跟踪对照，对已见坐姿更强；VIRGO 则用前景三维几何反馈帮助维持物体交互，二者不能只凭单项排名判断。
- [VIRAL](./paper-viral-humanoid-visual-sim2real.md) 同样用特权教师和 BC/DAgger，但使用 RGB 学生与分层执行配方；VIRGO 的学生以外部运动参考及点云为条件，直接输出关节动作。两篇论文不是同一项目。

## 结论

VIRGO 的证据支持用一套冻结策略覆盖多类给定参考的全身交互，最明显的仿真收益在未见物体任务的完成进度。

- 先固定参考、物体与起点，分别测完成比例、完整成功率和失败类型，不用单一均值取代三项。
- 同时比对纯 BC、学生访问状态上的教师标注和视觉消融，分别定位分布偏移与感知反馈的贡献。
- 上机先校验相机深度、躯干坐标、动作时序与接触是否可观测；超出可见或可达范围，应设置退回或停止条件，而不是假设会自动改写参考。

## 工程实践与局限

论文附录区分仿真与真机的去噪步数（10 对 2）及前景点云构造；先对齐输入坐标、参考相位和实际控制周期，再比较迁移结果。点云反馈适合在可观测、可达范围内修正偏差，不能保证从摔落、遮挡或需要彻底更换抓法的情况恢复。部署输入是运动参考，不是单独给目标文本就由策略自行规划任务。

**源码运行时序图不适用。** 截至 2026-12-01，[官方项目页](https://virgo-humanoid.github.io/)未提供可运行的 VIRGO 实现或权重，上图是根据论文整理的方法示意。

### 源码运行时序图

**不适用**：已核对 arXiv:2611.35328 全文及参考来源，原文及公开主页均未提供可独立运行与核验的官方源码仓库入口。

## 关联页面

- [人形移动操作](../tasks/loco-manipulation.md)：对照运动与接触的耦合。
- [DAgger](../methods/dagger.md)：解释为什么采集学生访问状态。
- [Diffusion Policy](../methods/diffusion-policy.md)：对照条件去噪与滚动动作执行。
- [移动操作纵深 Stage 3](../../roadmap/depth-loco-manipulation.md#stage-3-全身技能学习跟踪--残差与视觉分层)：全身技能学习与视觉反馈。

## 参考来源

- [arXiv v1 论文全文归档](../../sources/papers/virgo_arxiv_2611_35328.md)
- [官方项目页与演示归档](../../sources/sites/virgo-humanoid.md)

## 推荐继续阅读

- [OmniRetarget 原文](https://arxiv.org/abs/2509.26633)：先理解如何在人体到 G1 的映射中保留交互几何。
- [VIRAL 原文](https://arxiv.org/abs/2511.15200)：比较仿真视觉蒸馏与真机迁移的另一种接口。
