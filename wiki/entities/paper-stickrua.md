---
type: entity
project_id: stickrua
arxiv: "2612.50021"
project: https://stickrua.github.io/
tags: [paper, humanoid, robot-use-agent, whole-body-control, loco-manipulation, sim2real, agibot, ustc, world-model]
status: complete
updated: 2027-01-01
summary: "StickRUA 冻结 System 2 程序化生成六部件位姿运动并选择 D/P/T 反馈模式，StickMimic S0 50 Hz 跟踪执行；G1 仿真 827/900，X2 真机 299/360。"
original:
  - ../../sources/papers/stickrua-arxiv-2612-50021.md
sources:
  - ../../sources/papers/stickrua-arxiv-2612-50021.md
  - ../../sources/sites/stickrua.md
related:
  - ../methods/whole-body-motion-tracking.md
  - ../methods/robot-agent-harness.md
  - ../tasks/loco-manipulation.md
  - ./paper-poinsot.md
  - ./paper-steerwbc.md
  - ./paper-supermimic.md
---

# StickRUA：让推理智能体编写六部件运动意图 / From Mind to Humanoid Motion with Stick Figures

[论文 v1](https://arxiv.org/abs/2612.50021v1) · [官方项目页、演示轨迹](https://stickrua.github.io/) · [网页展示仓（非训练部署代码）](https://github.com/stickrua/stickrua.github.io)

## 一句话定义

System 2 根据场景几何逐阶段编写六部件同步位姿及跟踪条件，StickMimic System 0 以50Hz关节目标执行同一运动意图的精确、动态或地形适应版本。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| RUA | Robot-Use Agent | 通过工具和反馈操作机器人 |
| WBC | Whole-Body Control | 全身控制 |
| D | Dynamic | 无全局定位的动态跟踪 |
| P | Precise | 定位下的精确跟踪 |
| T | Terrain | 地形自适应跟踪 |
| WM | World Model | 可微动力学与接触模型 |
| EMA | Exponential Moving Average | 难度采样历史平滑 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 研究团队 | 中国科大、智元机器人、合肥综合性国家科学中心人工智能研究院 |
| 作者 | Liang Qin、Haolin Song（项目负责人）、Sen Xu、Delong Li、Min Wang、Wengang Zhou、Zhihui Peng、Houqiang Li |
| 版本 | 2026-12-31 arXiv v1 |
| 本体 | Unitree G1 仿真、AGIBOT X2 真机，两本体分别训练同结构 S0 |
| 发布 | 展示网站、部分轨迹可读；未找到控制源码、权重或完整任务基准；展示素材许可未确认 |

## 为什么重要

高层技能调用通常把下肢与多部位协调交给规划器；全关节直接输出又超出秒级推理的反馈带宽。用稀疏同步参考与可选择的误差反馈，Agent 能定义动作协调，却不需要承担20ms实时控制周期。

## 方法与核心原理

- **System 2 / Harness：** 冻结推理模型根据指令、当前观测和任务状态确定阶段目标。头部相机与同步 LiDAR 投影提供目标可见面的度量位置与水平栅格高程区间，编译含路点、朝向、时序等的运动程序；可使用步态生成、腕姿态工具、只读动作例库，不能直接回放例库。六部件（头、骨盆、双腕和双踝）各为三维位置加SO(3)方向，共同固定参考坐标和时钟；编译到50Hz，检查格式/旋转/帧间速度，不保证接触可行性。阶段结束后观测反馈、重查几何再生成下一程序。
- **System 0 / StickMimic：** 将全部六部件轨迹（3+6维旋转表征×6×10帧，100ms间隔）编码为32维；短期反馈另取4个20ms间隔参考帧。状态含10帧本体/踝运动/历史动作及参考支撑信息；定位误差依有效位和年龄衰减；局部21×33高程图、共享解码器输出29关节目标50Hz。这里50Hz是执行器策略，不是语言推理更新率。
- **反馈与意图区分：** 运动编码始终含六轨迹，条件只掩码误差通路和高程。D 无全局定位，保留参考骨盆相对位移与本体姿态误差；P 使用定位的骨盆世界误差、全部位姿误差与可用高程；T 保留水平骨盆误差加局部高程，允许偏离标称踝轨迹，手腕节奏依然经运动token。P/T 定位年龄因子为有效位乘1减归一化年龄平方（年龄0.5时权0.75，年龄1时为0），并非保证无效数据时稳定。
- **训练：** 17.6万候选动作来源 BONES-SEED / MotionDecode / AMASS，按三模式筛选；共享可微世界模型模仿 SuperMimic，8步监督学习、32步想象滚动反传、γ=.99；物理500Hz/控制50Hz，命令延迟0/20/40ms、扫描噪声、dropout，地形在预测躯干姿态采样。条件独立奖励与 critic（部署不多三个策略），采样目标20/35/45%，优化目标权重0.25/0.35/0.40；八张H20每卡2048环境、50,000迭代。
- **损失选择：** D/P偏动作模仿，P加世界位置、最大六点误差及腕向；T偏上身、路线与地形触地，引入5个摆脚底点扫描最高障碍+25mm净空、15点单踏面支撑与边缘裕量、滑移和立面接触惩罚。不能仅在训练后屏蔽脚误差便假定可上楼。

## 流程总览

```mermaid
flowchart TD
  A["语言指令与阶段状态"] --> B["冻结 System 2"]
  O["相机 + LiDAR + 本体"] --> B
  B --> C["六部件同步位姿与 D/P/T 条件"]
  C --> D["轨迹编译、格式与速度检查"]
  D --> E["六轨迹编码器：540 至 32 维"]
  C --> F["条件化误差反馈 + 高程"]
  E --> G["共享 StickMimic System 0"]
  F --> G
  G --> H["29关节目标，50 Hz"]
  H --> O
  H --> J["阶段结果"]
  J --> B
```

## 实验与评测

180个指令与场景对，每类30，每法5次，G1 MuJoCo 900次；另X2每类30指令×2次=360次真机。每例重新生成程序，专家按全阶段判据检验，人工干预或安全停机失败、无重试。表1、表3反推出的整数如下（非原始日志）：

| 系统 | 精确 | 感知 | 交互 | 地形 | 动态 | 组合 | 总成功 |
|---|---:|---:|---:|---:|---:|---:|---:|
| StickRUA G1仿真 | 147/150 | 141/150 | 132/150 | 134/150 | 143/150 | 130/150 | 827/900（91.9%） |
| RUA+ScaleBFM仿真 | 114/150 | 130/150 | 81/150 | 55/150 | 65/150 | 66/150 | 511/900（56.8%） |
| StickRUA X2真机 | 56/60 | 53/60 | 46/60 | 50/60 | 52/60 | 42/60 | 299/360（83.1%） |

同工具/样例/反馈/Astra6.3的RUA基线依控制器各有适配器，不能单独归因于模型结构。SONIC适配器下脚轨迹由 planner 生成，不同于六目标由Agent写入；SteerWBC感知仅少1成功试验。消融固定P（同训练权重）总体91.9→71.6%，地形89.3→49.3%、动态95.3→53.3%、组合86.7→46.7%；无几何查询物体交互88→34.7%，无阶段反馈组合86.7→57.3%，去地形足部奖励地形63.3%；共享critic82.2%。

## 与其他工作对比

- **POINSOT：** 五部件（骨盆、双掌、双踝），用π0.5学习动作输出并让冻结tracker执行。StickRUA增加头部、明确6D姿态和同步时间轴，以预训练推理模型直接编程，不训练独立S1 VLA；仍训练各本体S0。两者使用不同场景及指标，不可直接比成功率。
- **Agent2Body：** [原论文](https://arxiv.org/abs/2612.43096) 提供短动作/感知/回执命令接 SONIC，50Hz底层、全部234任务在MuJoCo；StickRUA明确六部件时序，S0根据反馈条件执行，并报告独立X2真机结果。均非LLM直接输出实时力矩。
- **SteerWBC：** 按命令关键点子集学习跟踪；StickRUA 无论误差通路掩码如何，完整六点轨迹仍进入编码器。SuperMimic 是其可微世界模型源方法，而非该策略无需训练的证明。

## 工程实践

官方展示目录可解析18项演示、25段轨迹、17,259帧均50Hz；首例851帧每帧六组位置与四元数有限、归一化误差4.44e-16；播放器对 figure-eight 另做显示坐标变换，展示数据不可直接作为真实采样。适用时验证坐标、轨迹时戳、定位有效性、脚面净空和接触边界；模式转换时必须单独验证连续性、稳定性和控制器独立停止保护。独立复算表格及公式详见[来源](../../sources/papers/stickrua-arxiv-2612-50021.md)，未独立训练或实机运行。

## 局限与风险

真实交互及组合占32/61失败，准确运动不必然产生正确物体位移，跨阶段终止姿势也可能导致后续目标不可达。G1仅仿真、X2真机各自训练，不支持G1实机或同一权重跨本体的结论。未见训练/部署源码、权重、完整基准日志与推理实时性数据，网站展示和论文CC BY不等于控制栈开源。不能把编译器速度检查、奖励或定位衰减当形式安全证书。

## 结论

保持完整运动意图、按物理情形改变误差监督与执行反馈，能兼顾稀疏程序表达和低层运动适应。识别其优势的关键是全系统的任务评价、条件对照和实机边界，而非仅看片段效果。

## 关联页面

- [全身动作跟踪](../methods/whole-body-motion-tracking.md)、[Robot Agent Harness](../methods/robot-agent-harness.md)、[移动操作](../tasks/loco-manipulation.md)
- [POINSOT](./paper-poinsot.md)、[SteerWBC](./paper-steerwbc.md)、[SuperMimic](./paper-supermimic.md)

## 参考来源

- [原论文与独立数值审计](../../sources/papers/stickrua-arxiv-2612-50021.md)
- [官方网页及展示轨迹核查](../../sources/sites/stickrua.md)

## 推荐继续阅读

- [SuperMimic 论文](https://arxiv.org/abs/2610.28480) · [SteerWBC 论文](https://arxiv.org/abs/2612.40660)
