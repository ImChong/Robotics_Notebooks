---
type: entity
project_id: apollo-world
tags: [paper, baidu, autonomous-driving, world-models, simulation]
status: complete
updated: 2026-12-05
arxiv: "2611.36445"
project: https://apollogo.com/apolloworld
summary: "百度 Apollo World 将反应式交通参与者、因果相机与 LiDAR 生成、实采道路高斯重建接入同一驾驶闭环，支持场景反事实对照与连续虚拟行程。"
original:
  - ../../sources/papers/apollo_world_2611_36445.md
sources:
  - ../../sources/papers/apollo_world_2611_36445.md
  - ../../sources/sites/apollo_world.md
related:
  - ../methods/generative-world-models.md
  - ../methods/visual-3d-reconstruction.md
  - ./paper-worldengine-2606-19836.md
---

# Apollo World：规模化构建可驾驶世界

**英文：** Apollo World: Building Driveable Worlds at Scale

## 一句话定义

让生产驾驶栈观察生成的相机和 LiDAR 数据，自己决定下一步怎么开，再让仿真里的其他交通参与者根据自车动作作出反应，从而超出固定日志回放的单一未来。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| DiT | Diffusion Transformer | 同步生成相机与 LiDAR 的主体 |
| 3DGS | 3D Gaussian Splatting | 从实采日志重建可按视角渲染的场景 |
| ADE | Average Displacement Error | 预测轨迹相对记录轨迹的平均位移误差 |
| DMD | Distribution Matching Distillation | 将去噪过程蒸馏为少步生成 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 机构 | 百度（Baidu）Apollo World 团队 |
| 报告 | Chao Ban 等，arXiv:2611.36445v1，2026-11-26 |
| 输出 | 带反应式交通的车辆状态，以及因果同步的多视相机和 LiDAR 观测 |
| 验证 | 作者报告的离线评估、渲染评测与生产驾驶栈仿真；不是道路安全认证 |

## 为什么重要

回放只能回答「在原驾驶记录中发生了什么」。Apollo World 把交通行为和传感器生成拆为两个可干预的部分：可以保持起始场景不变，改变自车选择或背景车倾向，观察车辆和观测如何共同演化。这也使连续行程里上一处的操作可以影响下一处遭遇，而不必每个测试场景都重置。

## 核心原理

1. **Agentic World：先生成参与者，再更新行为。** 对遮挡区域和进入传感范围的新参与者补齐历史状态与目标。响应模型从按车辆、骑行者、行人等类别构建的短轨迹词表中选动作；行为克隆、闭环监督微调和强化微调用于缓解多步漂移和碰撞。运行时响应可校验、可退回短时域规划器，不等于响应模型从不出错。
2. **Generative World：按因果顺序生成观测。** 以地图、物体布局与状态为条件；如果有实地场景重建，则可用高斯渲染作为几何和外观锚点。在同步的针孔、鱼眼和 LiDAR 表示之间做几何感知交互。先双向流匹配，再改为因果生成，并用自身生成历史训练与少步蒸馏，最后做高斯条件端到端微调。
3. **Gaussian Scene Reconstruction：把日志变成可重用场景。** 背景、自车、可移动参与者分层，联合相机与 LiDAR 监督同一套几何，处理扫描与卷帘快门的采样时间差。长路线按道路结构划分重叠块，共用几何并用不同 traversals 的嵌入表达外观差异，再跨块渲染融合。

## 闭环流程

```mermaid
flowchart LR
  Log["地图和实采日志"] --> GS["可选：重建分块高斯场景"]
  Log --> Agent["生成与更新交通参与者"]
  GS --> Gen["因果生成相机和 LiDAR"]
  Agent --> Gen
  Gen --> Stack["Apollo Go 驾驶栈"]
  Stack --> Controls["转向、油门、制动"]
  Controls --> Ego["车辆动力学推进自车状态"]
  Ego --> Agent
  Ego --> Gen
```

该图映射报告 §2–5 的系统机制，不代表可执行的公开源码入口。

## 工程实践

评估同一驾驶栈时，先固定起始场景、路线、天气与参与者目标，再分别运行固定回放与反应式交通；独立记录碰撞、路线进度和异常退出。若隔离交通行为模型的能力，应记录是否启用兜底规划器，不将规划器挽救的回合当成模型原始预测成功。评测生成器时分别保留针孔、鱼眼和 LiDAR 指标。

源码运行时序图：**不适用**（未核实到该报告的公开可运行入口）。

## 评测

- **响应（Tables 2–4）：** 常规离线集由 SFT 转为 RFT 后，碰撞率 1.51% → 0.60%，4 秒 ADE 0.74 → 0.78 m。用反应式参与者替换固定回放，常规仿真无碰撞场景比例 92.32% → 98.94%；挖掘出的安全关键场景集上的 93.68% 也是仿真结果，不是实车无事故率。反应式对照还改变了交通参与者行为，不能把差值归因为驾驶栈升级。
- **生成（Tables 7–9）：** 布局条件评测用 200 个留出场景。35 步双向教师与 4 步因果学生相比，针孔视角 FVD 38.8 → 45.0，鱼眼视角 FVD 48.7 → 43.4；LiDAR Chamfer 距离 0.275 → 0.333 m。去噪步数下降不等于同倍端到端提速，也不代表所有质量指标改善。
- **重建（Table 10）与行程（§5）：** 十段 nuScenes 的交替留帧评测上，作者报告 PSNR 28.36，相比 SplatAD 27.54；两者 LiDAR ray-drop 准确率分别为 93.7% 与 93.8%。连续路线与变密度交通是仿真演示，不是道路泛化统计。
## 与其他工作对比

原报告在相同数据上对 OmniDreams 的公开单视角模型做适配，比较只覆盖前向针孔 FID/FVD，不代表与其他方法比较多传感器闭环。与 World Engine 的区别则在于证据重心：Apollo World 强调逐步传感器生成与连续驾驶，World Engine 强调长尾场景下的策略后训练。

## 结论

**关键是让自车动作同时改写交通行为和下一帧传感器输入。**

1. 固定回放与反应式世界回答的是不同问题，两种结果不能作为同一个上路指标。
2. 少步因果生成支持闭环，但需要单独测量延迟与各传感模态的质量。
3. 高斯重建提供同一场景的度量约束，不足以证明策略已通过现实验证。

## 局限与风险

- **复现边界：** 未验证本报告配套训练/推理代码、权重或完整数据下载，未运行仿真。做独立验证时应分开记录渲染质量、传感器一致性、交互真实性及驾驶阶段指标；不能以单一视频质量分数替代安全验收。

## 关联页面

- [生成式世界模型](../methods/generative-world-models.md)：区分场景条件、因果生成与动作反馈。
- [视觉三维重建](../methods/visual-3d-reconstruction.md)：实采相机与 LiDAR 的共享度量几何。
- [World Engine](./paper-worldengine-2606-19836.md)：同样使用可交互道路场景，但重点是驾驶策略长尾后训练。两篇评测设定不同，不作直接数值排名。

## 参考来源

- [报告全文核对记录](../../sources/papers/apollo_world_2611_36445.md)
- [官方项目入口及开放状态](../../sources/sites/apollo_world.md)

## 推荐继续阅读

- [技术报告全文：§2–5](https://arxiv.org/html/2611.36445v1)，按交通响应、因果生成、高斯重建和系统闭环顺序对照。
