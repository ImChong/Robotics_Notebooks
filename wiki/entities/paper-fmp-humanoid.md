---
type: entity
project_id: fmp-humanoid
tags: [paper, humanoid, motion-prior, flow-matching, reinforcement-learning, unitree-g1]
status: complete
updated: 2026-12-10
arxiv: "2611.38630"
project: "https://fmp-humanoid.github.io/"
summary: "FMP 用冻结的流匹配先验从机器人自身短运动窗构造局部跟踪参考，为 PPO 提供可分组的风格奖励，部署仅运行策略。"
original: ../../sources/papers/fmp_humanoid_arxiv_2611_38630.md
sources:
  - ../../sources/papers/fmp_humanoid_arxiv_2611_38630.md
related:
  - ../methods/amp-reward.md
  - ../methods/smp.md
  - ../methods/imitation-learning.md
  - ../tasks/humanoid-locomotion.md
  - ../tasks/loco-manipulation.md
  - ./paper-athlete-reactive-humanoid-tennis-tgmm.md
---

# FMP：人形控制的流匹配运动先验 | Flow-Matching Motion Prior for Humanoid Control

## 一句话定义

FMP 用冻结的流匹配先验，从机器人最近 0.2 秒的运动生成一个随任务变化的跟踪参考，把风格约束放在强化学习训练里，不放在真机推理环里。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| FMP | Flow-Matching Motion Prior | 生成显式邻近参考的流匹配运动先验 |
| AMP | Adversarial Motion Prior | 对抗判别器提供风格奖励 |
| SMP | Score-Matching Motion Prior | 用冻结去噪模型的预测误差提供风格奖励 |
| PPO | Proximal Policy Optimization | 用任务与风格回报优化策略 |
| IMU | Inertial Measurement Unit | 演示中用于本体观测的惯性测量单元 |

## 为什么重要

击中球或把箱子放到目标点，并没规定怎么垫步、挥拍和收手。把示范作为分布而非固定时间轨迹，能保留任务探索；把先验输出变成参考窗，又能查看到底是哪组运动特征偏离了示范。

## 核心机制

1. 将人类数据重定向到 G1，用短运动窗训练速度场并冻结。网球以预估触球点、出球方向和距触球时间为条件，搬箱以箱和目标的相对位置为条件；不是所有任务都必须条件化。
2. 对策略滚动窗归一化，在投影时间 τₛ 处将原窗与高斯噪声线性混合，沿条件速度场向干净端做四步 Euler 积分。每个环境在回合内固定同一噪声样本。
3. 比较原窗和参考窗的分组残差，按训练初期统计的误差尺度归一化，得到风格奖励并与任务奖励联合训练 PPO。奖励依任务使用加和或乘法门控，并非都直接相加。只保留所需误差组即可改变被约束的身体部位；投影本身仍覆盖全身。
4. 真机只运行策略，不加载先验或参考动作。网球仍依赖外部动捕与球飞行预测生成命令；“只运行策略”不等于不需要外部观测。

```mermaid
flowchart LR
    A["重定向人类运动窗"] --> B["拟合并冻结流速度场"]
    C["策略与仿真交互"] --> D["最近 0.2 秒运动窗"]
    D --> E["按投影时间混合噪声"]
    B --> F["条件流积分"]
    E --> F
    G["任务上下文"] --> F
    F --> H["参考窗"]
    D --> I["分组残差与风格奖励"]
    H --> I
    I --> J["与任务奖励联合做 PPO"]
    J --> C
    J --> K["导出策略，不导出先验"]
```

## 工程实践

先在同一命令分布、初始状态和任务奖励下，对照仅任务、无条件先验、条件先验。分别记按正反手分层的干净击球率、落点误差、运动距离和每控制步耗时，不以一个均值代替。τₛ 越小，噪声占比越大、参考越受条件影响；接近 1 时参考趋近输入，奖励引导变弱。飞行命令、本体历史和先验投影是三个不同环节，应分别记录延迟。

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 实验与真机证据

- 网球第一阶段仿真（表 II，三种子）：条件 FMP 击球 81%±8%、干净击球 59%±4%、符合命令的击球 48%±11%；无条件 FMP 击球 7%±1%，仅任务奖励 8%±8%。条件 SMP 的击球率 80%±5%，不能把 1 个百分点的均值差当成显著优势。
- 搬箱仿真（表 III）：目标点放箱成功率从纯任务的 43%±39%、无条件 FMP 的 55%±13% 到条件 FMP 的 83%±1%。最终距离和成功放置是不同指标。
- 论文展示 G1 无额外微调完成走向目标、转向、风格步态、搬箱及同一策略的正反手。项目页视频含对拉；网页可交互体验的是 **50 Hz 的第一阶段仿真策略**，不是遥控真机。论文表 II 不是一组真机成功率。网球第二阶段改用 2 kHz 物理解算球拍接触，不能拿网页演示替代。

## 与其他工作对比

| 方法 | 具体跟踪参考 | 策略训练时的主要取舍 |
|---|---|---|
| DeepMimic 式跟踪 | 有，通常来自预先指定的片段 | 目标明确，须管理片段和时间对齐 |
| [AMP](../methods/amp-reward.md) | 无，判别器评分 | 与策略共同训练；论文表 IV 的冻结判别器跨任务复用退化，在线 AMP 的运动距离则更低 |
| [SMP](../methods/smp.md) | 无，冻结模型给去噪误差 | 可复用；条件网球击球均值与 FMP 接近 |
| FMP | 有，从自身近期运动投影 | 不需对齐示范，可分组检查，但训练每个控制步多四次批量先验前向 |

## 结论

FMP 的价值是让运动先验告诉策略“往哪个动作改”，而不只给一个风格分数。对于网球这类稀疏事件，任务条件比单纯加一个通用先验更关键。

## 局限与风险

抖动校正和跌倒窗投影是离线参考质量的示例，不是跌倒保护器。低噪声时可能保留错误挥拍并收敛到单一动作（论文观察到偏正手）；过强投影则丢失当前时序。公开演示与数据不构成可复现的完整训练栈；项目页仍标注代码即将发布。

## 关联页面

- [AMP 风格奖励](../methods/amp-reward.md)：同样在任务奖励之外加入动作分布信息，但不生成跟踪目标。
- [人形行走](../tasks/humanoid-locomotion.md)：可跨目标到达与转向任务复用冻结先验。

## 参考来源

- [论文 v1：§IV–V、表 II–V 与附录](https://arxiv.org/html/2611.38630v1)
- [ETH Zurich 项目页、真机视频与网页仿真](https://fmp-humanoid.github.io/)
- [来源归档](../../sources/papers/fmp_humanoid_arxiv_2611_38630.md)

## 推荐继续阅读

- [模仿学习](../methods/imitation-learning.md)与 [SMP](../methods/smp.md)：按时间跟踪和分布约束的区别。
- [人形移动操作](../tasks/loco-manipulation.md)与 [ATHLETE 网球策略](./paper-athlete-reactive-humanoid-tennis-tgmm.md)。
