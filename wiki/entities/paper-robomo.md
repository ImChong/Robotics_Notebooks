---
type: entity
project_id: robomo
tags: [paper, world-model, whole-body-control, humanoid]
status: complete
updated: 2026-12-10
arxiv: "2612.06159"
project: "https://robo-mo.github.io/"
summary: "RoboMo 以掩码潜空间扩散合成人形全身参考，用跟踪策略与可微状态世界模型回传闭环跟踪误差，并在 Unitree G1 展示文本与音乐驱动动作。"
original: ../../sources/papers/robomo-arxiv-2612-06159.md
sources:
  - ../../sources/papers/robomo-arxiv-2612-06159.md
  - ../../sources/sites/robomo.md
related:
  - ../methods/generative-world-models.md
  - ../tasks/humanoid-locomotion.md
  - ../methods/whole-body-motion-tracking.md
---

# RoboMo：用跟踪器引导的可微世界模型连接人形运动生成与全身动力学 | RoboMo: Bridging Humanoid Motion Generation and Whole-Body Dynamics via a Motion-Tracker-Guided Differentiable World Model

## 一句话定义

RoboMo 将文本或音乐转成全身参考轨迹，用跟踪策略驱动的可微动力学预测估计轨迹可执行性，再以跟踪误差改进生成器。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| VAE | Variational Autoencoder | 把重定向后的全身动作压到潜空间 |
| FID | Fréchet Inception Distance | 论文用动作表征估计生成与数据分布差异 |
| MPJPE | Mean Per Joint Position Error | 平均关节位置误差 |

## 为什么重要

动作看起来自然不等于给定身体和跟踪器能稳定完成。RoboMo 分开检查条件匹配、参考动作的运动学质量与闭环执行质量，避免只看生成视频。

## 核心机制

- 文本语义与分层音乐时序特征分别作为条件。重定向的人形参考经过 VAE，参与带掩码的潜空间扩散；改变可见上下文可以生成完整片段、补中间过渡或延续轨迹。
- 收集预训练动作跟踪策略的闭环数据，用状态、控制与历史训练可自回归滚动的可微世界模型。对生成参考滚动预测执行状态，将参考与预测的跟踪误差沿可微路径反传以优化生成分布，而不是要求物理仿真器原生可微。
- 长文本分解为局部语义片段，先得到各自参考，再按两端已知上下文补过渡；执行仍由动作跟踪器完成。本文世界模型预测的是机器人动力学状态，不是 RGB 视频。

```mermaid
flowchart LR
    A["文本分段或音乐时序特征"] --> B["掩码潜空间扩散"]
    B --> C["解码参考并补全过渡"]
    C --> D["跟踪策略驱动可微状态滚动"]
    D --> E["估计参考与执行的跟踪误差"]
    E --> B
    C --> F["部署时交给全身动作跟踪器"]
```

## 工程实践

迁移时将生成器、跟踪器、世界模型及两套评测分别锁版本。先在仿真按参考轨迹和过渡段汇报提前终止率、跟踪误差，再看真机定性样例。已核对论文和项目页的原始 HTML；该页面提供 PDF、方法图和演示，但未见可运行训练/推理代码或检查点。

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 评测与对比

| 比较（作者报告） | 无物理引导 → RoboMo |
| --- | --- |
| 文本动作，Isaac Gym / MuJoCo（表 II） | 95.14% → 99.16% / 95.90% → 98.91% |
| 音乐舞蹈，Isaac Gym / MuJoCo（表 IV） | 88.29% → 92.79% / 84.69% → 91.89% |
| Unitree G1（图 6、9–10） | 展示文本和音乐驱动的全身动作及长序列；未按同一仿真口径给出真机成功率 |

99.16% 是 Isaac Gym 文本参考的跟踪成功率，较无物理引导高 4.02 个百分点；同一消融中根位置误差由 312.62 降至 213.44 mm。论文未给可单独重算该比例的完整分母与判据。作者新增的[状态预测图](https://robo-mo.github.io/#world-model-accuracy)报告文本／音乐多步状态预测 MSE 分别低于 0.019／0.023，参照是仿真状态，不是实机跟踪误差。新增[长序列展示](https://robo-mo.github.io/#long-horizon)仍不提供真机成功率。

## 结论

先合成想要的动作，再用该机器人可执行的闭环状态约束生成器，可减小运动学参考到全身执行之间的落差。

## 局限与风险

- 仿真成功率不能视作真机可靠性；真实支撑、滑动和扰动的鲁棒性还依赖具体跟踪器与本体。
- 世界模型多步滚动有模型偏差；不能把代理跟踪误差当作真实碰撞或稳定性保证。

## 关联页面

- [生成式世界模型](../methods/generative-world-models.md)：区分可微状态滚动与视觉未来生成。
- [人形机器人运动](../tasks/humanoid-locomotion.md)：按本体及参考类型比较闭环跟踪。
- [全身动作跟踪](../methods/whole-body-motion-tracking.md)：最终驱动真实关节的策略层。

## 参考来源

- [论文归档](../../sources/papers/robomo-arxiv-2612-06159.md)
- [官方项目页归档](../../sources/sites/robomo.md)

## 推荐继续阅读

- [全身动作跟踪](../methods/whole-body-motion-tracking.md)：理解参考、跟踪器与部署状态的职责边界。
