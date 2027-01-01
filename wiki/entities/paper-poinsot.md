---
type: entity
project_id: poinsot
arxiv: "2612.42774"
project: https://xiaodao-chen.github.io/poinsot/
tags: [paper, humanoid, loco-manipulation, vla, sim2real, light-origins, sysu, pku, hkust-gz, hku, hkust, hitsz]
status: complete
updated: 2027-01-01
original:
  - ../../sources/papers/poinsot-arxiv-2612-42774.md
sources:
  - ../../sources/papers/poinsot-arxiv-2612-42774.md
  - ../../sources/sites/poinsot.md
related:
  - ./paper-stickrua.md
  - ../methods/whole-body-motion-tracking.md
  - ../methods/robot-motion-retargeting-workflow.md
  - ./paper-steerwbc.md
  - ./paper-supermimic.md
summary: "用骨盆、双掌、双踝的显式 29 维目标连接程序化仿真示范、π0.5 与冻结全身跟踪器，实现 5 Hz 重规划和 50 Hz 位置反馈执行。"
---

# POINSOT：五点表征的仿真训练人形移动操作 / A Five-Point View of Simulation-Only Training for Humanoid Loco-Manipulation

## 一句话定义

将 VLA 的动作空间改为骨盆、双掌和双踝的目标，既可在仿真中有针对性地修正手掌而不改落脚参考，又可在真实机器人执行时按新位姿持续计算误差。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| VLA | Vision-Language-Action | 视觉语言动作模型 |
| WBC | Whole-Body Control | 全身控制 |
| FK | Forward Kinematics | 正运动学求掌踝姿态 |
| IK | Inverse Kinematics | 关键姿态与接触参考优化 |
| PD | Proportional–Derivative | 关节目标跟踪 |

## 为什么重要

| 项 | 内容 |
|---|---|
| 机构 | 亮源新创（Light Origins）、中山大学、北京大学、香港科技大学（广州）、香港大学、香港科技大学、哈尔滨工业大学（深圳） |
| 作者 | Hongming Chen、Yudong Fan、Qize Yu 等；Qiming Zhang、Ping Luo、Tingxiang Fan 共同通讯 |
| 论文 | arXiv v1，2026-12-26；9 页 §I–V，公式 1–14、图 1–6、表 I–IV |
| 平台 | 29 actuated joints 的 Unitree G1，双 Dex1-1 平行夹爪 |

五点不是五个三维坐标：手掌有姿态，骨盆有航向。显式空间接口便于修正目标与复用标签，低层 tracker 仍有内部 latent，且换 tracker 后仍需验证追踪域和动力学兼容性。

## 核心原理

### 接口与频率

| 数据块 | 维度与定义 |
|---|---|
| 骨盆 | 3 位置 + sin/cos 航向 2 = 5 |
| 双掌 | 每只 3 位置 + 6D 旋转 = 9×2 |
| 双踝 | 每只 3 位置 = 3×2 |
| VLA 每步 | 五点目标 29 + 双夹爪闭合命令 2 = 31 |
| Tracker encoder | 每 50 Hz tick 看 11 个目标（0.04 s 间隔，覆盖 0.4 s），每目标五点 29 + 关节参考 58，追加 6 个 mask = 963 |
| Tracker decoder | 64 维 tanh latent + 10 帧本体（每帧 q29、速度29、角速度3、重力3、前动作29，共93），推导 994 维输入；输出 29 关节控制量 |
| VLA | π0.5 flow matching 全参数微调；输入三机载视图、29D关节位置、3D骨盆系重力、技能文本；未来 50 步（1 s），5 Hz 重规划；对照试验保留上次 9 步前缀 |

命令 encoder 将位置误差转换至实测航向系，掌部旋转误差使用相对旋转前两列；骨盆竖向误差仍保留。跟踪器输出默认关节姿态加缩放后的偏移，由 PD 跟踪。VLA 不直接吃物体真值或 odometry，低层将每个 chunk 起始骨盆航向坐标的目标转换至固定世界系，之后用持续更新的里程计和 FK 重新计算误差。

### 地形条件世界模型与精确跟踪

借鉴 SuperMimic 的可微世界模型反传 RL：训练平地与合成楼梯、下蹲、跪姿；地形局部高度扫描输入世界模型和 critic，随预测骨盆位姿重算，真实 tracker 不直接接收高度扫描。多尺度指数核组合保持目标附近误差的梯度敏感性；对命令用随机游走、白噪声、偏航偏置模拟里程计误差，世界模型及奖励仍用真值。

### 数据与部署

1. 场景代码生成几何及关键 pose：IK、支撑多边形、步态落脚，MotionBricks 填充相邻关键姿态，保留支撑脚并修复手部接触，过滤穿透、滑步、终态不可行。
2. 执行时冻结 tracker。平移/旋转物体、根据测得物体/腕部姿态调整抓握手掌（位置偏移、旋转测地线插值、接近段 standoff、延后闭合）；放置时使用饱和 PI 横向偏移，饱和暂停积分。保留原脚踝目标不意味着实际脚轨迹或平衡绝不受影响。
3. 同一程序定义碰撞几何与 three.js 网格渲染，记录真实执行的关节和物体状态，多外观、标定畸变、内外参、传感器延迟与图像形成随机化；只保留成功 rollout。训练监督是修正后五点和夹爪，部署无需仿真物体真值。

```mermaid
flowchart LR
  REF["人体重定向与楼梯参考"] --> WM["地形条件世界模型训练 WBC"]
  WM --> FROZEN["冻结五点 tracker"]
  CODE["任务代码和场景"] --> MOT["关键 pose 与 MotionBricks"]
  MOT --> SIM["冻结 tracker 仿真执行"]
  FROZEN --> SIM
  SIM --> CORR["仿真物体与腕姿态修正手掌"]
  CORR --> SIM
  SIM --> DATA["成功轨迹与 three.js 渲染"]
  DATA --> VLA["微调 π0.5"]
  VLA --> TASK["31 维 targets 50 步，5 Hz 重规划"]
  TASK --> CTRL["冻结 tracker 50 Hz"]
  FROZEN --> CTRL
  CTRL --> G1["29 关节目标与夹爪"]
  G1 --> STATE["里程计、FK、本体与相机"]
  STATE --> CTRL
  STATE --> VLA
```

## 评测与证据

| 作者实验协议 | 关键结果与边界 |
|---|---|
| Tracker：MuJoCo 1 ms physics（1000 Hz）、50 Hz control；128 未见 GRAIL 楼梯 clip，每段 3 次 | 92.2% vs Anchor 1 50.0%、加楼梯 SuperMimic 39.1%；上楼97.4%，下楼87.0%；平地67个10s窗口均值手部误差1.3cm、旋转1.0°，SuperMimic+stairs 2.5cm/1.8° |
| 两 VLA 同 tracker、同 657 条参考 × 24 外观 = 15,768 训练 episodes，各 1 epoch | 评估原/改色同几何且使用训练中的同 657 参考，1,314 episodes 每模型：五点 1,300/1,314 (98.9%)，latent 537/1,314 (40.9%)；共同成功532、仅五点768、仅latent5、共同失败9 |
| 固定五点表示，100条分层样本，3轮，理想位置采样保持（无附加噪声/延迟，控制50 Hz） | 5 / 10 / 25 / 50 Hz 位置反馈成功率 91.7/97.3/98.7/99.3%；latent 无位置误差更新35.0%（不同子集）。5 Hz 最旧样本180ms，10 Hz为80ms |
| 物体位置增广，20参考×20位置×3外观=1200，基线同样本量，3×100次/任务评估 | 桌面55.0→92.7%，地面26.7→85.3%，床29.3→87.7%；测试位移仍在增广范围 |
| 同一 checkpoint、同一 tracker 真机 G1：四任务各3次 | 楼梯+抓取2/3，按钮/通门3/3、床取物投箱3/3、地面取物3/3。RTX 5080 笔记本 Wi-Fi 约120ms，Odin 里程计，操作员发每技能指令并切换 |

同一冻结 decoder 仍实时读取本体；latent 预测跳过位置误差 encoder。因此 98.9% vs 40.9% 的**对比同时改变动作表示和可用位置反馈**，不是孤立证明任何 latent 都劣于显式位置。采样率消融支持位置反馈的重要性，但没有精确分离表示和反馈的因果贡献。配对计数、维度与样本数已独立算术复核，不是模型复现。

## 结论

核心价值为可编辑的显式目标与快环位置反馈共用接口，而不是把全身控制从 latent 完全移除。

- 分清 VLA 5 Hz 与 tracker 50 Hz：反馈频率超过 VLA 是有意义的，但应量化观测年龄和误差。
- 训练数据复用依赖动作目标的语义和物理约定，仍需验证新的 tracker 适配范围。
- 同一训练轨迹的闭环成功率不等于新地形、新本体或任务的泛化。
- 真实部署只有 3 次/任务，且需外部里程计和人工技能切换；不要把它表述为自主长程盲走或全库真机验证。

## 与已有方法对比

- [SuperMimic](paper-supermimic.md)：模型式 RL 训练基座；POINSOT 增加地形条件、位置回授及掌部多尺度误差。
- [SteerWBC](paper-steerwbc.md)：稀疏关键点低层，两者均应区分输入目标和关节执行；POINSOT 的新贡献在 VLA 数据生成与闭环接口。

## 工程实践与局限

部署的实际本体接口需要标定坐标、关节排列/缩放、里程计时基和夹爪状态。论文未给出完整部署源码或真实端到端时延分布；120 ms 是作者报告 Wi-Fi 链路值，不能当作所有环节 latency。未见发布模型权重、数据集或训练实现。

## 源码运行时序图

**不适用**：2026-12-29 项目页 Code 为 coming soon，无官方可运行训练/推理/真机实现入口。因此本页流程仅基于论文，未执行训练或仿真。

## 关联页面

- [StickRUA](./paper-stickrua.md) — 六部件同步轨迹由冻结 S2 编写而非训练 VLA 输出，条件化 StickMimic S0；G1 仿真与 X2 真机分别训练策略。

- [全身动作跟踪](../methods/whole-body-motion-tracking.md)
- [动作重定向流程](../methods/robot-motion-retargeting-workflow.md)
- [SteerWBC](paper-steerwbc.md)
- [SuperMimic](paper-supermimic.md)
- [移动操作纵深](../../roadmap/depth-loco-manipulation.md)

## 参考来源

- [原文归档](../../sources/papers/poinsot-arxiv-2612-42774.md)
- [官方项目页归档](../../sources/sites/poinsot.md)

## 推荐继续阅读

- [论文](https://arxiv.org/abs/2612.42774v1)
- [官方演示](https://xiaodao-chen.github.io/poinsot/)
