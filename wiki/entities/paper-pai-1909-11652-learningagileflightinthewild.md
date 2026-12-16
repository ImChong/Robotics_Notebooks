---
type: entity
project_id: loquercio-high-speed-flight
doi: "10.1126/scirobotics.abg5810"
project: https://rpg.ifi.uzh.ch/AgileAutonomy.html
code: https://github.com/uzh-rpg/agile_autonomy
tags: [curated-index, physical-ai, awesome-physical-ai, paper, paper]
status: complete
updated: 2026-12-15
arxiv: "2110.05113"
summary: "四旋翼在仿真中模仿带场景几何的专家，部署从含噪深度和状态估计预测短期避障轨迹。论文报告仿真与真机评估，并提供 ROS 仿真、训练与权重。"
related:
  - ../entities/awesome-physical-ai-natnew.md
  - ../overview/awesome-physical-ai-technology-map.md
  - ../concepts/sim2real.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/loquercio_high_speed_flight_2021.md
  - ../../sources/repos/uzh-rpg-agile-autonomy.md
  - ../../sources/sites/uzh-agile-autonomy.md
  - ../../sources/papers/pai_awesome_1909_11652_learning-agile-flight-in-the-wild.md
  - ../../sources/repos/awesome-physical-ai-union-catalog.md
  - ../../sources/repos/awesome-physical-ai-natnew.md
  - ../../sources/repos/awesome-physical-ai-aichr.md
original:
  - ../../sources/papers/loquercio_high_speed_flight_2021.md
---

# Learning High-Speed Flight in the Wild

## 一句话定义

Loquercio 等在仿真中以能读到场景几何的专家训练四旋翼轨迹策略，再以机载深度和状态估计驱动短视野避障。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| SGM | Semi-Global Matching | 用双目图像生成含噪深度 |
| MPC | Model Predictive Control | 跟踪选中的局部轨迹 |
| DAgger | Dataset Aggregation | 在学习策略访问的状态补采专家示范 |
| WTA | Winner Takes All | 让多个候选覆盖不同轨迹模式 |

## 为什么重要

局部障碍感知的误差与处理延迟会压缩剩余规划时间。作者让学习模块直接预测若干短轨迹，控制器仍独立跟踪。该节点也对应 Awesome Physical AI 第 333 项。

## 核心机制

```mermaid
flowchart LR
  env["仿真参考轨迹与特权几何"] --> expert["采样多条局部专家示范"]
  expert --> train["深度、本体与参考条件下学习多个轨迹"]
  train --> model["部署时预测轨迹和代价"]
  sensor["机载深度和状态估计"] --> model
  model --> mpc["选轨迹，交给跟踪控制器"]
```

## 评测与指标

- 真机试验覆盖森林及多种自然、人造环境。论文描述 10 m/s 时性能下降，并讨论特权专家采样可行性、动力学误差和感知时延。
- 表 1 的平均处理延迟为 FastPlanner **65.2 ms**，Reactive **19.1 ms**，本文方法同一桌面 CPU **10.3 ms**，机载 **41.6 ms**。同平台和机载结果应分列。
- 图 4 和附录 S1–S2 分别比较仿真场景、扰动与障碍密度。图 7 分开比较标签初始化、多模态输出、深度与训练数据收集策略。

## 与其他工作对比

- **vs 传统建图–规划管线（FastPlanner，表 1）**：FastPlanner 依赖显式局部建图与轨迹规划，同一桌面 CPU 平均处理延迟为 **65.2 ms**；本文以特权专家仿真蒸馏的短视野轨迹预测将同平台延迟降至 **10.3 ms**（机载 **41.6 ms**）。
- **vs 反应式局部避障基线（Reactive，表 1）**：Reactive 平均处理延迟为 **19.1 ms**；本文在高速与高障碍密度工况下通过多模态轨迹候选输出提升可飞性。
- **vs 内部设计消融（图 7）**：分别比较标签初始化、单模态 vs WTA 多模态输出、深度输入与 DAgger 示范聚合对避障成功率的影响。

## 结论

该系统展示了仿真监督训练的局部轨迹策略如何适配未见环境，部署仍依赖状态估计、深度与快速跟踪控制。

- 把图 4 的仿真成功率和真机试验分开报告。
- 复现先验证深度与状态时间对齐、模型推理频率和轨迹跟踪，再改任务设置。
- 报告场景密度、试验数和失败定义，避免跨速度或硬件直接横比。

## 源码运行时序图

入口见 [固定版本实现归档](../../sources/repos/uzh-rpg-agile-autonomy.md)。下图对应官方仿真评测。

```mermaid
sequenceDiagram
  participant U as 评测者
  participant S as simulation.launch
  participant T as test_trajectories.py / Trainer
  participant P as PlannerBase
  participant A as C++ agile_autonomy
  U->>S: 启动仿真与轨迹节点
  U->>T: 读 test_settings.yaml，开始 perform_testing
  T->>P: 开始仿真试验
  S-->>P: ROS 深度与里程计
  P->>P: _generate_plan 和 trajectory_decision
  P-->>A: trajectory_predicted / MultiTrajectory
  A->>A: 对齐参考并调用跟踪控制器
  T->>T: 归档试验指标
```

## 工程实践与局限

构建链为 ROS/Flightmare 和 TensorFlow。官方仓库提供仿真评测、训练与预训练权重。论文指出高速下稀疏可行轨迹、蓄电池和执行器变化、传感时延都会影响表现。各实验工况与计算设备见作者公开全文。

## 关联页面

- [awesome-physical-ai（natnew）](../entities/awesome-physical-ai-natnew.md)
- [awesome-physical-ai（aichr）](../entities/awesome-physical-ai-aichr.md)
- [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md)
- [Physical AI 策展清单对比](../comparisons/awesome-physical-ai-curated-lists.md)

- [模仿学习](../methods/imitation-learning.md)：对照示范数据与策略训练。
- [DAgger](../methods/dagger.md)：用于理解示范聚合。

## 参考来源

- [Learning High-Speed Flight in the Wild](../../sources/papers/loquercio_high_speed_flight_2021.md)

- [`sources/papers/pai_awesome_1909_11652_learning-agile-flight-in-the-wild.md`](../../sources/papers/pai_awesome_1909_11652_learning-agile-flight-in-the-wild.md) — 本条目策展摘录
- [`sources/repos/awesome-physical-ai-union-catalog.md`](../../sources/repos/awesome-physical-ai-union-catalog.md) — 双清单并集目录
- [sources/repos/awesome-physical-ai-natnew.md](../../sources/repos/awesome-physical-ai-natnew.md)
- [sources/repos/awesome-physical-ai-aichr.md](../../sources/repos/awesome-physical-ai-aichr.md)
- 主链接：<https://arxiv.org/abs/2110.05113>
- 核对（2026-11-02）：原编号 1909.11652 对应《Deep Dynamics Models for Learning Dexterous Manipulation》，已按 arXiv 官方记录更正为 2110.05113（依据：API 标题《Learning High-Speed Flight in the Wild》/作者 Loquercio, Kaufmann, Ranftl, Müller, Koltun, Scaramuzza/提交日期 2021-10-11；摘要为仿真特权学习、零样本迁移真机的高速四旋翼飞行，与本页一句话定义相符；清单标题 Agile 为清单写法）
- [UZH 官方项目与开放资源](../../sources/sites/uzh-agile-autonomy.md)

## 推荐继续阅读

- [natnew/awesome-physical-ai](https://github.com/natnew/awesome-physical-ai)
- [aichr/awesome-physical-ai](https://github.com/aichr/awesome-physical-ai)
- [原文 / 官方入口](https://arxiv.org/abs/2110.05113)
