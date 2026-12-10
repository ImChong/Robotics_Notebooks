---
type: overview
tags: [vla, world-action-model, robot-use-agent, benchmark, nvidia]
status: complete
updated: 2026-12-10
summary: "依据 NVIDIA SRL ICLR 2027 投稿调查解读机器人基础模型、数据构成和可比评测；区分榜单规则、观测权限、运行开销与开放权重。"
original:
  - ../../sources/blogs/nvidia_srl_iclr_2027_robot_vla_wam_state.md
related:
  - ./hub-vla.md
  - ../concepts/world-action-models.md
  - ../entities/libero-benchmark.md
  - ../entities/robodojo.md
  - ../entities/robolab.md
---

# ICLR 2027 机器人 VLA/WAM 研究现状 | State of Robot VLA/WAM Research at ICLR 2027

## 一句话定义

NVIDIA SRL 的 Moritz Reuss 用 1,162 篇筛选后的投稿和公开数据、榜单与技术报告，梳理机器人基础模型的研究走势；工程上最有用的不是总榜排名，而是它把**策略、工具、观测、时间与适配开销**拆开，提醒读者比较同一工作条件下的方法。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| RFM | Robot Foundation Model | 原文对通用机器人策略和基础模型的总称 |
| VLA | Vision-Language-Action | 原文主要指以视觉语言模型为骨干的策略 |
| WAM | World-Action Model | 原文重点讨论借助视频或世界模型骨干的策略 |
| RUA | Robot-Use Agent | 语言模型直接选动作，或通过工具/技能驱动机器人 |
| RFFM | Robotics-First Foundation Model | 作者给主要从物理交互数据起训的路线所用术语 |
| UMI | Universal Manipulation Interface | 手持夹爪采集机器人兼容示范的接口 |

## 为什么重要：年度统计怎么读

| 指标 | 原文结果 | 不能直接推出 |
|---|---|---|
| ICLR 2027 投稿样本 | 1,162/42,699（2.72%）；每个 OpenReview ID 只计一次 | 不是录用数；对比 2026 的 164 条窄检索或 193 条回筛，不是统一口径同比 |
| 统计窗口内公开数据 | 约 20.2 万小时，约 70% 是人类第一视角视频；该类视频约 88% 不含手姿或动作标签 | 不是通用策略可直接使用的动作监督量；不能与单个闭源模型的内部数据量混算 |
| 基准采用 | 标准 LIBERO 562 篇；RoboDojo、RoboLab 或 MolmoSpaces 至少之一共 51 篇 | 使用次数不代表采用相同闭环协议，也不代表对应各基准所有版本的难度 |
| 开放权重 | 1,000 h 左右门槛下 32 个模型族，29 个确认、3 个推定 | 开放权重不等于开放训练语料、许可不限或能完整重训；不是性能排名 |

## 核心原理：数据、模型与执行的趋势

- **WAM 与辅助监督：** 249 篇投稿的主题匹配不是互斥分类。把未来视频当作训练监督，在推理时只生成动作，可减少在线等待；另一方面，VPP2 等工作研究显式预测。应分别核对「训练是否用预测监督」和「部署是否生成预测」。
- **记忆与跨本体：** 做真假记忆对照，优先需要依赖历史才能成功的任务；跨本体除了对齐动作槽位，还要核对手眼视角、动作单位、末端坐标与目标本体覆盖。不要假设固定预算下，混入越多形态收益越高。
- **VLA 强化学习与质量：** 原文区分冻结骨干后的残差策略、去噪噪声空间引导、学习式模拟器中的训练、以及学习奖励。数据质量仅 6 条标题/关键词匹配，不能解释成只有六篇做过数据清洗。
- **机器人优先模型：** 作者把以物理交互数据为主、从头训练大部分参数的路线与 VLM/视频骨干继续训练分开。这个分类不等于效果已经优于 VLA 或 WAM。

## 工程实践：一条可复核的评测流程

```mermaid
flowchart TD
    A["确定目标任务：稳态操作、精细接触或长程恢复"] --> B["固定基准版本、场景、随机种子和成功判据"]
    B --> C["锁定 RGB、标定 RGB-D 或特权状态等观测等级"]
    C --> D["对齐环境步数、实际时间与适配预算"]
    D --> E["同条件执行纯策略、工具式智能体或快慢双系统"]
    E --> F["分别记录完整成功、部分进度、实际用时与每次成功成本"]
    F --> G["复核恢复动作及失败样本，再进入小规模真机验收"]
```

- **先定比较对象。** [LIBERO](../entities/libero-benchmark.md) 可做低成本回归；原文建议用 [RoboDojo](../entities/robodojo.md) 拆开成功率与进度、用 [RoboLab](../entities/robolab.md) 看真实数据训练策略在 real2sim 中的表现。三个基准并非同一环境或评测协议。RoboTwin 2.0 的 clean→random 与混合干净/随机数据训练也不能合并排名。
- **不要按报分反推实时性。** 原文记载 RoboLab-120 上 AMP1 公开榜为 86.0%，报告内 Gemini 4 Argon 配置为 85.6%，二者不得混写。RoboDojo-Sim 未严格受限的智能体最高接近 82%，而文章所示同一时点的合规智能体 37.3%、纯策略 40.9%；这些均非本文独立重测，且原文声明在 12 月 RoboDojo 验证更新之前取值。
- **显式计入代价。** 分别记录仿真时间和墙钟时间；将失败试验的用量也纳入每次成功成本。说明是否用校准深度、特权对象状态、任务专用技能、历史记忆或额外练习。对接快慢双系统时另查重规划和恢复间的连续控制期限。

## 局限与风险

- **算力不是因果解释。** 原文的 GPU 小时跨不同硬件与训练阶段，未换算为可比 FLOPs，且不含部分继承的骨干训练。不能依据这些数据宣布哪条架构的缩放曲线更好。

## 关联页面

- [VLA 与基础策略知识链](./hub-vla.md) · [世界动作模型概念](../concepts/world-action-models.md)

## 参考来源

- [NVIDIA SRL 原文归档](../../sources/blogs/nvidia_srl_iclr_2027_robot_vla_wam_state.md) · [筛选、基准和数据统计附录](https://research.nvidia.com/labs/srl/projects/vla-iclr-2027/#appendix)

## 推荐继续阅读

- [Fast-WAM](../entities/paper-fast-wam.md)：区分训练阶段的未来视频监督与部署阶段的动作输出。
- [AMP1](../entities/paper-apple-amp1.md)：核查校准相机、规划接口与模型开销。
