---
type: entity
tags: [paper, manipulation, dexterous-manipulation, reinforcement-learning, sim2real, world-model, wuji-robotics]
status: complete
updated: 2026-12-01
arxiv: "2611.39288"
project_id: dexmimicanything
project: https://dexmimicanything.github.io/
original: ../../sources/papers/dexmimicanything_arxiv_2611_39288.md
sources:
- ../../sources/papers/dexmimicanything_arxiv_2611_39288.md
- ../../sources/sites/dexmimicanything.md
related:
- ../methods/toporetarget-interaction-preserving-dexterous-retargeting.md
- ../tasks/manipulation.md
- ../tasks/teleoperation.md
summary: 舞肌科技从几何物体上的人手示教学一个手物协同跟踪器；在已知参考与动捕条件下，迁移到 Wuji Hand 2 的五种新工具。
---

# DexMimicAnything：从人类示教学可泛化的手内操作 / DexMimicAnything: Learning Generalizable In-Hand Manipulation Skills from Human Demonstrations

## 一句话定义

DexMimicAnything（DMA）在仿真中训练同一套手指闭环跟踪策略，给定同步的手物参考及工具状态后，可组合旋转、平移与重抓握技能，在未见过的工具上运行而不逐件微调。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| DMA | DexMimicAnything | 考察手和物体能否沿同一参考协同运动 |
| HOI | Hand–Object Interaction | 手与物体的交互，对应同步示教轨迹 |
| MBRL | Model-Based Reinforcement Learning | 用可微动力学模型中的想象轨迹更新策略 |
| PPO | Proximal Policy Optimization | 文中的无模型训练对照 |
| SR | Success Rate | 仿真为全帧位姿达标，真机为完成全部阶段 |
| TP | Task Progress | 真机完成阶段的比例，不等同完整成功 |

## 为什么重要

开环复播即便关节位置跟得准，也可能丢失接触；逐对象或逐参考训练则不容易扩展。DMA 把训练重点放在不同几何物体间可复用的局部接触，而把任务目标和腕部轨迹留给示教、遥操作或未来上层模块。

| 项目 | 内容 |
|---|---|
| 机构 | 舞肌科技（Wuji Technology） |
| 数据 | DexEmpla：34 件基础几何物体、5,041 条轨迹、40.1 小时训练示教；另有 315 条训练物体和 120 条未见物体评估参考 |
| 采集 | Wuji Glove 记录 21 个手部关键点，光学动捕测腕与物体，时间对齐、重采样到 50 Hz 并重定向 |
| 平台 | MuJoCo Warp 50 Hz；真机为 20 自由度 Wuji Hand 2、7 自由度 Tianji 臂与光学动捕 |

## 核心原理

```mermaid
flowchart LR
  glove["Wuji Glove 与腕部、物体动捕"] --> refs["同步与重定向，补参考支撑标签"]
  refs --> sim["仿真手物转移与接触监督"]
  sim --> wm["可微世界模型预测状态与多指接触"]
  wm --> imagined["想象滚动，回传收益梯度"]
  imagined --> actor["训练统一手指残差策略"]
  target["参考腕部与手物轨迹"] --> local["按当前手与参考手选取局部表面点"]
  shape["工具网格与当前手物状态"] --> local
  local --> actor
  actor --> fingers["20 个手指关节目标"]
  target --> arm["机械臂直接跟随参考腕位姿"]
```

- **局部表面配对：** 从网格采样 2,048 点，分别按当前手、参考手的连杆邻近性选 32 点且去重；把同一表面点在当前与参考腕坐标系中的坐标配对，用 PointNet 编码。无需先检测真实接触来选点。
- **接触奖励：** 用 0.5 秒重力释放测试标记参考帧是否需手支撑；仿真中还需至少两根手指接触，才为该帧的物体跟踪计奖。想象滚动里以预测接触概率替代硬门控。
- **可微世界模型：** 用 8 步转移窗学习状态变化和多指接触，从 32 步想象回报向策略传梯度。对象 ID 嵌入只用于训练的模型与价值估计，部署策略看的是几何和状态，不依赖训练对象 ID。
- **复位：** 优先从低回报片段探索，但将持续失败的 1 秒片段作为复位起点排除，缓解重定向穿模导致的无效复位；排除预算最高 5%。

## 源码运行时序图

**不适用。** 截至 2026-12-01，作者项目页仅提供演示与统计，数据按钮标为待发布，未核验到 DMA 可运行实现或模型权重。

## 实验结果与对比

| 评估 | 作者报告 | 读法 |
|---|---|---|
| 仿真，训练物体的新参考 / 未见物体 | DMA 80.4% / 69.7%；最强对照 ConTrack 式专家为 49.8% / 32.7% | 位移误差 ≤50 mm 且旋转误差 ≤45°须在所有参考帧达标；专家按参考单独训练 |
| 局部几何消融 | 相同点对编码器下，全局 64 点 41.4%，局部 64 点 69.7%（未见物体） | 区别在选点范围；不应把增益归给更多点 |
| 真机五种新工具、六项任务 | 预录动作跟踪 71.1%（64/90）；遥操作 80.0%（72/90） | 各模式每任务 15 次、不重试；成功要求完成全部阶段且不掉工具；遥操人员可实时对齐参考 |
| 真机阶段进度 | 预录跟踪 83.5%，遥操作 90.2% | 这是完成的阶段比例，不是完整任务成功率 |
| 训练效率对照 | 同参考、输入和种子下，作者报告 MBRL 为 1×H200、约 4.7 小时；4×H200 的 PPO 约 18 小时接近其成功率 | 约 15 倍指该配置的 GPU 小时差，不是部署加速 |

## 结论

DMA 的证据是同一套手内控制器能迁移到未见工具，不是机器人自行规划并完成工具任务。

- 评估控制器泛化时，把未见轨迹与未见物体分开；重复使用原几何并不能验证物体泛化。
- 对照开环手部误差与物体姿态是否达标，避免把指尖轨迹相似当成稳定交互。
- 验收真机时拆报预录跟踪、在线遥操、完整成功与阶段进度，保留掉落和外部更正记录。

## 工程实践

- 用 50 Hz 参考、时间对齐的腕／物体位姿及明确的网格坐标系检查输入；先核实重定向后的穿模和不可能复位。
- 真机复现应分开验收腕部逆运动学链路与手指反馈策略。上层若要自主对准，再加入工具外部目标的可观测性并独立评测。
- 在选择数据投入时先覆盖接触几何、手掌重力方向和重抓握组合。文中增加时长的试验保持 34 件训练物体不变。

## 局限与风险

- 采集和真机部署依赖光学动捕，且需要已知工具几何与同步参考；没有验证仅靠视觉或不提供参考的自主工具使用。
- 策略只控制手指，不能主动改变腕部轨迹。需要惯量和腕–指相互配合的长条物体转动、薄片操作，以及未被观测的外部啮合目标，仍容易失败。
- 论文、视频与图表可读，但 DexEmpla 下载、可运行实现与权重尚未核验。目前只做原文核对，未独立复跑。

## 关联页面

- [TopoRetarget 方法](../methods/toporetarget-interaction-preserving-dexterous-retargeting.md)：负责将人手示教映射到机器人手，DMA 在重定向后补可反馈的控制器。
- [操作任务](../tasks/manipulation.md) · [遥操作](../tasks/teleoperation.md)
- [SimToolReal](./simtoolreal.md)：对象中心参考对照，仿真比较中的本体及轨迹协议不同。
- [接触丰富操作纵深 Stage 3](../../roadmap/depth-contact-manipulation.md#stage-3-contact-rich-策略进阶)

## 参考来源

- [论文全文核对：arXiv:2611.39288v1](../../sources/papers/dexmimicanything_arxiv_2611_39288.md)
- [作者项目页与发布状态](../../sources/sites/dexmimicanything.md)

## 推荐继续阅读

- [原文 PDF](https://arxiv.org/pdf/2611.39288v1)：表 III–V 分别说明仿真对照、两种真机协议和组件消融。
- [作者项目演示](https://dexmimicanything.github.io/)：对比预录动作跟踪与在线遥操作。
