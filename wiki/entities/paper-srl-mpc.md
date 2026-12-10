---
type: entity
project_id: srl-mpc
tags: [paper, mpc, reinforcement-learning, navigation, multi-robot, control-barrier-function, hku, sustech, umich, siat]
status: complete
updated: 2026-12-10
arxiv: "2608.21175"
venue: NeurIPS 2026
project: https://hku-sail.github.io/srl_mpc/
related:
  - ../methods/model-predictive-control.md
  - ../methods/reinforcement-learning.md
  - ../methods/penalty-barrier-augmented-lagrangian.md
  - ../overview/open-source-8-papers-technology-map.md
  - ../../roadmap/depth-navigation.md
original:
  - ../../sources/papers/srl_mpc_arxiv_2608_21175.md
sources:
  - ../../sources/papers/srl_mpc_arxiv_2608_21175.md
  - ../../sources/sites/srl-mpc-hanruihua.md
  - ../../sources/repos/srl-mpc.md
summary: "SRL-MPC 用机器人占据形状的最短线提取 GSF，由 PPO 在线更新 MPC 参数；局部优化器软罚二阶 HOCBF 残差并输出控制。25 台仿真主表成功率 92%；v2 三种子 89.7% ±0.6 pp；6 台同底盘真机配对试验 17/20 对 ORCA 12/20。"
---

# SRL-MPC：面向形状感知的强化学习模型预测控制 / Shape-Aware Reinforcement Learned Model Predictive Control

## 一句话定义

用强化学习按局部拥挤程度调整路径跟踪、控制代价和安全裕度，差速机器人仍由显式 MPC 产生速度指令；邻居的形状进入优化，而不是统一近似成圆盘。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| MPC | Model Predictive Control | 滚动优化，执行预测控制序列首项 |
| HOCBF | High-Order Control Barrier Function | 二阶离散形式耦合相邻预测时刻 |
| GSF | Geometric Separation Feature | 最近分离方向与集合间距离 |
| PPO | Proximal Policy Optimization | 训练三项参数的自适应策略 |
| OOD | Out-of-Distribution | 分布外测试，不等同于真机迁移 |

## 为什么重要

带货架、拖车或不规则外壳的移动平台，外接圆可能把可通过的空间判为不可通过，过小的圆又会低估转弯时的扫掠区域。SRL-MPC 把形状变化留在几何和优化层，学习模块只在有限范围里调整权重和安全距离，便于与手调 MPC 做消融对照。

| 项 | 内容 |
| --- | --- |
| 机构 | 香港大学、南方科技大学、密歇根大学、中国科学院深圳先进技术研究院 |
| 会议 | NeurIPS 2026；全文核对版本为 arXiv:2608.21175v2（2026-11-27），保留 v1 历史入口 |
| 控制接口 | 2D 形状与邻居名义轨迹输入；差速底盘线速度与角速度输出 |

## 核心原理

1. **Q1 几何更新。** 用支撑函数表达两个凸占据集合的最短距离；实现从名义轨迹上的占据集合提取最短分离方向与距离。圆形可用闭式方向，凸多边形由 Shapely/GEOS 最短线计算。固定维的是每对每时刻的 GSF，不是整个求解时间与邻居数无关。
2. **PPO 调参。** 自观测为前向速度和三个当前参数，近邻分离特征按三个通道、五邻居、五步排列，总计 79 个标量。策略输出有界增量，更新位置跟踪权重、相对参考控制的偏差权重和 `d_safe`；航向权重固定。
3. **Q2 局部优化。** 固定几何方向并线性化运动学，软罚二阶 HOCBF 负残差的平方，保留运动学、输入与输入增量的硬约束。主表每控制步一轮外迭代；v2 另评估多轮。求解后只执行首个控制量。

### 流程总览

```mermaid
flowchart LR
    State["局部状态与名义预测"] --> Geo["Q1：占据集合最短线与 GSF"]
    Shape["凸轮廓或凸分量"] --> Geo
    Geo --> Policy["PPO：有界参数增量"]
    State --> Policy
    Geo --> Opt["Q2：局部 MPC 与二阶残差软罚"]
    Policy --> Opt
    Ref["参考轨迹与硬输入约束"] --> Opt
    Opt --> Control["执行首个线速度和角速度"]
    Control --> State
```

## 工程实践

- 论文以 IR-SIM 随机凸多边形场景训练；训练密度固定 15 台，控制周期 0.1 s，预测五步；选择五个近邻供策略观测，其中三个纳入 HOCBF 残差。到达目标的机器人停驻，仍可能堵住其他机器人的路径。
- 密集避碰的调试建议：同时统计整局完成、碰撞、超时，而非只看到达机器人的平均速度。把几何更新、策略与控制输出延迟分别测量；控制求解墙钟不能替代完整端到端时延。
- **源码运行时序图：不适用。** [官方仓库](https://github.com/hku-sail/srl_mpc)可读，但[最新核对快照](../../sources/repos/srl-mpc.md)公开的是项目站点和演示，未见控制器源码、训练/仿真入口或权重。此处 Mermaid 是论文方法图，不是源码调用链。

## 评测

| 来源与口径 | 20 台 | 25 台 | 如何读 |
| --- | --- | --- | --- |
| v2 表 1，训练种子 0，每设定 100 局 | 93% | **92%** | 所有机器人到达且无碰撞、无超时才计成功；25 台另有 6% 碰撞、2% 超时 |
| v2 表 10，训练种子 1–3 | 91.0% ±2.6 pp | **89.7% ±0.6 pp** | 均值 ± 跨策略样本标准差，非 300 局的置信区间 |
| 项目页历史快照，三条独立训练策略 | 91.0% ±2.6 pp | **86.7% ±0.6 pp** | 当前项目页已改为 89.7%，与 v2 表 10 一致；历史快照不作为当前结果 |

- **真机（v2 附录 A.10，表 11）：** 6 台相同底盘，控制器配置不同占据尺寸；20 对同起终点的试验中 SRL-MPC 成功 17/20，ORCA 12/20（碰撞分别 3/20、8/20）。25 个百分点是本样本的观察差值，双侧精确 McNemar 检验 p=0.125；不代表已验证不同硬件形状，更不是 25 台真机。
- **分布外仿真（v2 表 2）：** 同一检查点不重训，圆周交换从一轮外迭代的 56% 提升到两轮的 83%，仍低于 SARL 的 100%；穿行场景则由 85% 降至 77%。不能把增加迭代理解为普遍更安全。
- **耗时（v2 附录 A.6/A.11）：** 25 台主设置的 10.340 ±1.801 ms/台/步是控制决策墙钟按台数归一。另一个 20 台单轮剖析中，Q1、Q2、策略与参数应用分别是 5.994、3.188、0.058 ms/台/步；并非感知到执行的真机端到端时延。

## 对比与消融

- v2 表 3 的 25 台消融：固定参数 HOCBF-MPC **68%**，卡住后按规则切参数 **75%**，学习连续调参 **92%**；仅静态距离惩罚的分布式 MPC 为 **7%**。这是同一论文表内的比较。
- v2 表 1 的 25 台设置中，SARL 主要因碰撞失败（79%），而 AVOCADO 在该组没有碰撞但超时 89%。仅报碰撞率，容易把过度保守误判为适合部署。

## 局限与风险

- 局部 Q2 的 HOCBF 残差是软罚，并非部署中的无碰撞硬保证；感知、邻居短期预测和底盘模型误差会影响安全。v2 表 4 的 15 台实验中，执行延迟到三步（0.3 s）时成功率降至 2%，而策略参数滞后五步仍得 100%；该结果属于指定仿真扰动，不意味着真机可接受相同延迟。
- 非凸并集实验按原始形状求分离方向，支撑值与凸包等价（附录 A.7），不能视为对任意凹几何的硬约束。真机试验是受控室内环境，官方未提供足以复现评估的控制源码和权重。

## 结论

**SRL-MPC 的可迁移思路是让学习调度有界参数，而非把几何安全与底盘指令全部交给端到端策略。**

- 优先检查控制端时延和状态误差，不能用策略推理速度代表系统安全。
- 用形状感知 MPC、固定参数和规则调参作对照，分开判断几何表示与学习的贡献。
- 选型引用时标清是主表单策略、论文多种子、项目页历史快照还是真机配对，不混用。

## 关联页面

- [模型预测控制](../methods/model-predictive-control.md) · [强化学习](../methods/reinforcement-learning.md) · [罚函数与障碍函数](../methods/penalty-barrier-augmented-lagrangian.md)
- [导航纵深路线：Stage 3 学习型导航](../../roadmap/depth-navigation.md#stage-3-学习型导航)

## 参考来源

- [arXiv 全文核对归档](../../sources/papers/srl_mpc_arxiv_2608_21175.md)
- [官方项目页及 OOD 补充归档](../../sources/sites/srl-mpc-hanruihua.md)
- [官方仓库及代码开放核查](../../sources/repos/srl-mpc.md)

## 推荐继续阅读

- [SRL-MPC 原文 HTML（含原图）](https://arxiv.org/html/2608.21175v2) · [论文 PDF](https://arxiv.org/pdf/2608.21175v2) · [官方项目页](https://hku-sail.github.io/srl_mpc/) · [OpenReview 会议页](https://openreview.net/forum?id=voR1Kif1aw)
