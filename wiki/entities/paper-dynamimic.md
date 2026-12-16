---
type: entity
project_id: dynamimic-physics-informed-tracking
tags: [paper, humanoid, motion-tracking, world-model, contact, anu, agibot, hkust-gz, bit]
status: complete
updated: 2026-12-16
arxiv: "2611.32944"
project: https://xccyue.github.io/DynaMimic-site/
code: https://github.com/AgibotTech/Dynamimic
repository_owner: AgibotTech
summary: "DynaMimic 学候选支撑连杆的接触力旋量与广义残差，用显式刚体动力学进行可微状态更新；同地形输入下改善 A3 Parkour 和 GRAIL 跟踪误差。"
original: ../../sources/papers/dynamimic_arxiv_2611_32944.md
sources:
  - ../../sources/papers/dynamimic_arxiv_2611_32944.md
  - ../../sources/repos/agibot-dynamimic.md
  - ../../sources/sites/dynamimic.md
related:
  - ../tasks/humanoid-locomotion.md
  - ../methods/model-based-rl.md
  - ../concepts/whole-body-control.md
  - ./paper-supermimic.md
  - ./paper-grail.md
  - ./terrain-grounded-imagination.md
---

# DynaMimic：用显式动力学训练人形动作跟踪 | DynaMimic: A Physics-Informed World Model for Humanoid Motion Tracking

## 一句话定义

DynaMimic 不让世界模型直接猜下一帧姿态，而是让网络预测接触力与力矩及剩余广义力，再用人形机器人的已知动力学推进状态。

## 英文缩写速查

| 缩写 | 英文全称 | 用途 |
|---|---|---|
| WM | World Model | 可微的动力学代理模型 |
| MPJPE | Mean Per-Joint Position Error | 论文按 14 个跟踪连杆位置计算 |
| BPTT | Backpropagation Through Time | 将想象回报梯度穿过多步动力学 |
| PD | Proportional–Derivative | 由关节目标与状态计算执行器力矩 |
| HSI | Human–Scene Interaction | 借局部地形表示条件化交互动作 |

## 为什么重要

对[人形运动控制](../tasks/humanoid-locomotion.md)而言，手撑地和手刚离地时，同一个屈伸指令对身体的作用可能不同。用[基于模型的强化学习](../methods/model-based-rl.md)训练时，这类误差会沿想象轨迹传给策略。区分接触载荷与受力后的身体响应，可以用仿真已有的连杆力监督，不必额外手标接触。

## 核心原理与方法

1. **预测力，不直接回归状态。** 50 Hz 控制下，每步对 15 个候选支撑连杆预测 4 段各 5 ms 的六维力旋量，并预测一个 35 维广义残差。输出层限制法向载荷、平面摩擦与接触力矩，残差用于覆盖模型误差。
2. **解析动力学生成下一状态。** 对相邻两段取平均，得到两个 10 ms 的接触输入；统一参考点与坐标系后，以雅可比转置将力旋量投影到广义坐标，叠加 PD、被动力与残差，再用两次半隐式积分更新速度和位姿。
3. **交替训练。** 回放保存状态、动作和仿真接触力旋量；用 8 帧窗口做 7 步状态与力旋量监督，并正则化残差。更新策略时冻结世界模型和 critic，从回放起点想象 32 步并反传；部署不运行世界模型或 critic。
4. **地形条件。** 21×21、间距 0.1 m 的局部高度图随机器人的预测基座位姿重采样；策略和预测器使用同一地形观测，各自编码，critic 也使用局部地形。

```mermaid
flowchart LR
  P["跟踪策略"] --> S["并行仿真采样"]
  S --> B["状态、动作、连杆力旋量"]
  B --> W["七步状态及力监督"]
  W --> F["接触力旋量与残差预测"]
  F --> J["雅可比投影与刚体积分"]
  J --> I["32 步可微想象"]
  I --> U["跟踪回报与 critic 尾值"]
  U -->|反传更新| P
  H["可选：随预测位姿更新高度图"] --> F
  H --> P
```

## 工程实践

先核对力矩参考点、坐标轴和控制时钟，再读误差。论文将仿真接触点的力矩平移到连杆原点，和同一点的空间雅可比配对，避免把作用点偏差留给残差网络。部署评估需要区分根相对姿态、全局漂移和非足接触切换；不能从单独的平均回报推断这些指标均改善。

方法图依据论文 v2 图 2 和 §3。官方代码和 A3 数据现已公开：[v1.0.0 数据](https://github.com/AgibotTech/Dynamimic/releases/tag/v1.0.0)包含 50 Hz 的 LAFAN（60 条）、Parkour（22 条）和 GRAIL（9,736 条）重定向轨迹与相关地形。代码采用 Apache-2.0，发布包不含预训练权重。先用官方训练入口生成检查点，再按相同传感输入、训练预算及测试协议对照。

## 源码运行时序图

以下对应固定版本的 [`scripts/eval.py`](https://github.com/AgibotTech/Dynamimic/blob/635a38501fbf0ee56e60ded9a1ee4f780cbbfa11/scripts/eval.py) 和 [`evaluation.py`](https://github.com/AgibotTech/Dynamimic/blob/635a38501fbf0ee56e60ded9a1ee4f780cbbfa11/supermimic/src/supermimic/evaluation.py)，是仿真评估，不是真机时序。

```mermaid
sequenceDiagram
  participant E as scripts/eval.py
  participant R as evaluation.rollout
  participant A as actor
  participant S as mjlab 环境
  participant W as score_windows 与世界模型
  E->>E: 选动作缓存和本地检查点
  E->>R: 按批评估参考动作
  R->>S: 从参考初态重置
  loop 每个控制步
    R->>A: 参考目标与本体历史
    A-->>R: 关节动作
    R->>S: env.step(action)
    S-->>R: 状态、奖励与终止
    opt 提供世界模型且有有效七步窗口
      R->>W: 首帧真值与记录动作
      W-->>R: wm.dynamics 逐步预测，返回加权误差
    end
  end
  R-->>E: 逐轨迹指标和有效窗口统计
  E->>E: summarize 并写 JSON
```

## 实验与评测

作者每种方法、每个数据集训练一个策略，使用单张 H800。下表是论文表 1、3、4 的**世界坐标** MPJPE；地形行与同地形输入的基线比较。

| 评测设置 | SuperMimic → DynaMimic | 读法 |
|---|---:|---|
| LAFAN1，60 条完整动作 | 1,284.42 → 1,045.39 mm（−18.6%） | 两者均完成全部动作；根相对误差仅从 41.52 降到 39.62 mm，不能把全局改善解读成同等幅度的局部姿态改善 |
| LAFAN1，18 个困难片段 | 606.92 → 513.07 mm | 从片段首帧重置，不承接整轨迹漂移；根相对误差 61.53 → 49.41 mm |
| A3 Parkour，22 条 | 66.15 → 56.28 mm（−14.9%） | 同用高度图，均完成 22 条 |
| GRAIL，9,736 段地形动作 | 141.88 → 126.57 mm（−10.8%） | 同用高度图；评估训练参考库，不是未见地形泛化 |

表 5 的同分段消融：完整模型 240.63 mm，去接触监督 248.64 mm，去显式前向动力学 277.50 mm。表 2 的低强度非足接触组是 MPJPE 未改善的例外。A3 真机展示地面起身、侧手翻和越箱，原文未给完整成功率或多种子统计。

v2 表 S4 新增公共动作对照：两模型使用 A3 SONIC 成功完成的 920 个窗口中相同的起点和动作，第 32 步（0.64 秒）连杆位置误差由 70.70 降至 33.57 mm。这是开环预测误差，不是 SONIC 跟踪成绩，也不是全部候选窗口。附录三种子实验中，40,000 轮在单张 H800 上估计分别需约 5 小时（DynaMimic）和 4 小时（SuperMimic）；模型参数较少不代表训练较快。表 S6 的 GRAIL 同输入完成率从 93.94% 升至 95.62%，但坡面从 99.95% 降至 99.68%。

仓库另报 LAFAN1 留出 Subject 5 的五种子结果：无随机化的全局跟踪误差下降 15.0%；使用未在训练中出现的冻结 A3 SONIC 策略采样，两种世界模型共享 11,678 个七步动作窗口，第七步误差下降 44.3%。这一结果与论文表 S4 的 920 个 32 步窗口是两套协议。

## 对比

[SuperMimic](./paper-supermimic.md) 的纯学习转移直接拟合状态变化；DynaMimic 将动力学方程嵌进可微模型。同地形条件化的对比才隔离出结构改动的收益：例如 A3 Parkour 的 SuperMimic 只增加高度图，就从 363.24 降到 66.15 mm。与 [Terrain Grounded Imagination](./terrain-grounded-imagination.md) 对照时，要区分人形参考动作跟踪与腿足地形运动训练。

## 结论

- 把已知动力学保留在世界模型中，让网络学习不确定的接触和残差。
- 同地形输入和同参考协议是读对照结果的前提。
- 配套报告全局与根相对 MPJPE，避免把轨迹漂移当作局部动作误差。
- 训练时的解析模型及 critic 不随部署策略上机。

## 局限

地形试验使用训练参考库和已配对的地形几何。正文七步误差来自各自策略轨迹，附录另有公共动作对照。公开训练和评估源码不代表包含原实验模型：需本地策略与世界模型检查点；公共动作实验若无缓存，还要另备 A3 SONIC 包和检查点。结构化输出并不证明真实作用力准确，单卡耗时也不能外推为达到同一性能阈值的速度；真机演示不能外推到全库和任意地形。

## 关联页面

- [人形运动控制](../tasks/humanoid-locomotion.md) · [全身控制](../concepts/whole-body-control.md)
- [基于模型的强化学习](../methods/model-based-rl.md) · [GRAIL](./paper-grail.md)

## 参考来源

- [arXiv v2 全文与附录核对](../../sources/papers/dynamimic_arxiv_2611_32944.md)
- [官方代码、发布文件与复现条件](../../sources/repos/agibot-dynamimic.md)
- [项目主页与演示](../../sources/sites/dynamimic.md)

## 推荐继续阅读

先看 [SuperMimic](./paper-supermimic.md) 的想象梯度，再沿 [BFM 纵深路线 Stage 2](../../roadmap/depth-bfm.md) 比较接触转移、闭环跟踪与真机证据。
