---
type: entity
project_id: supernav-1-5-structured-spatial-memory
arxiv: "2611.29912"
project: https://zju3dv.github.io/SuperNav-1.5/
code: https://github.com/zju3dv/SuperNav/tree/main/SuperNav_v1_5
tags: [paper, navigation, vln, slam, spatial-memory, mobile-robot, zju, szu]
status: complete
updated: 2026-12-01
summary: "SuperNav-1.5 把可检索的语义记忆锚定到分区占用图，借助重定位在新时段复用地图和导航目标。"
original:
  - ../../sources/papers/supernav_1_5_arxiv_2611_29912.md
sources:
  - ../../sources/papers/supernav_1_5_arxiv_2611_29912.md
  - ../../sources/sites/supernav-1-5.md
  - ../../sources/repos/zju3dv-supernav-1-5.md
related:
  - ./paper-supernav-agentic-navigation.md
  - ../tasks/vision-language-navigation.md
  - ../methods/a-star.md
  - ../overview/navigation-slam-autonomy-stack.md
---

# SuperNav-1.5：面向智能体导航的结构化空间记忆 | Structured Spatial Memory For Agentic Navigation Systems

## 一句话定义

让导航智能体把可检索的场景记忆绑定到二维占用图，并在换起点后通过重定位把记忆位置重新变为可执行的导航目标。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| SLAM | Simultaneous Localization and Mapping | 同步定位和建图，为记忆提供几何坐标 |
| SR | Success Rate | 按基准成功条件计算的回合成功率 |
| SPL | Success weighted by Path Length | 兼顾成功与实际路径长度的指标 |
| ICP | Iterative Closest Point | 对候选几何变换进行精配准 |
| OVON | Open-Vocabulary Object Navigation | 开放词汇物体导航任务 |

## 核心信息

| 项目 | 信息 |
|---|---|
| 作者 | Jiarui Guo、Jinkai Zhang、Yuanhong Yu、Yongchen Zai、Futang Zhu、Ruizhen Hu、Sida Peng、Xiaowei Zhou |
| 机构 | 浙江大学、比亚迪新技术研究院、深圳大学 |
| 版本 | arXiv:2611.29912 v2，2026-11-24 |
| 平台 | Habitat-GS、HM3D-OVON、Demand-Bench；真机 Unitree Go2 |
| 相邻工作 | [SuperNav v1](./paper-supernav-agentic-navigation.md) 是基础导航执行框架；v1.5 是独立论文，研究可持续复用的地图记忆 |

## 为什么重要

图像描述能说出「见过饮水机」，却不一定能告诉机器人怎么再走过去。v1.5 把任务文本、可到达坐标和已探索状态分开维护。这样即使新回合从另一位置开始，也能在重新定位成功后复用旧信息，而不是仅把上一回合的聊天记录塞回上下文。

## 核心原理

- **构建记忆：** 仿真用 Cartographer 异步融合深度和里程计，Go2 使用已注册的 LiDAR 点和里程计维护代价地图；将自由空间按瓶颈和连通性分区。智能体选择有用地点创建节点，系统自动把节点绑定到当前位置。
- **补充探索证据：** 移动时缓存带位姿的关键帧，异步生成短描述。系统依据地图视线为未访问区域选择代表性描述；描述用来提示查探，不替代事实核验。
- **跨时段重定位：** 当前局部地图与旧地图不能直接混用。智能体可提出区域先验，几何匹配及冲突、覆盖和歧义门槛决定是否接受对齐；失败时保留本地坐标系。
- **查找与执行：** 用名称或关键词查节点，取地图坐标并规划；仿真先构建代价栅格，再做 A* 和离散动作编译。碰撞、受阻或位姿不符时按执行器逻辑重规划。

```mermaid
flowchart TD
  sense["深度或 LiDAR 与里程计"] --> map["更新二维占用图并分区"]
  rgb["移动中的 RGB 关键帧"] --> cap["生成描述并按几何视线关联"]
  map --> memory["带地图坐标的空间记忆"]
  cap --> memory
  request["任务与当前观测"] --> agent["智能体选择查询、标注或探索"]
  agent --> memory
  old["上一时段的冻结地图"] --> align["区域先验与几何对齐"]
  agent --> align
  align -->|通过才复用| memory
  memory --> planner["代价地图规划与运动执行"]
  planner --> sense
```

## 实验与结果

| 评测 | SuperNav → SuperNav-1.5 / 对照 | 口径 |
|---|---|---|
| HM3D-OVON | SR 73.33% → 80.00%；SPL 0.4105 → 0.4317 | 未见验证集 120 回合，成功半径 1 m，同一智能体预算组 |
| Habitat-GS 单目标 | SR 78.00% → 79.33%；SPL 0.4127 → 0.4246 | 150 项 |
| Habitat-GS 有序多目标 | SR 34.00% → 52.00%；SPL 0.1388 → 0.2494 | 150 项，不与单目标混算 |
| Habitat-GS 跨时段 | 同一新起点，无记忆／有记忆：SR 78.00%／82.00%，SPL 0.4364／0.5022 | 150 个单目标回合；复用前未知初始位姿 |
| Go2 | 展示重访、顺序多目标和需求驱动导航 | 定性示例，不是统计成功率 |

## 与其他方法对比

SuperNav v1 主要让智能体依靠交互历史选视觉目标；v1.5 则把目标与记忆绑定到几何地图，能在对齐后直接规划返回。在 Habitat-GS 的适配实验中，作者也比较了使用同一占用图的 HarnessVLN 事件记忆；这是同框架的记忆设计对照，不是完整上游系统之间的直接排名。

## 结论

主要增益出现在有序多目标与跨时段复用，而非平均分布在所有导航任务。

- 验证记忆是否有用，优先保留同一起点与任务，只切换记忆访问，并同时报告 SR 和 SPL。
- 记录对齐接受与拒绝、估计失败和执行失败，避免把地图漂移误判为语义记忆问题。
- 用新起点及相似布局测试错误匹配；感知或里程计质量变差时，不应只依据语言判断切换全局坐标。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  actor U as 研究者
  participant S as supernav stack
  participant H as Habitat 后端与 SLAM
  participant T as 智能体与记忆工具
  U->>S: stack run 或 stack run-paired
  S->>H: 启动配套服务，建立当前回合
  opt 成对时段的检索回合
    S->>H: 传入冻结地图快照
    T->>H: 报告候选记忆位置
    H-->>T: 几何重定位状态
  end
  loop 观测和动作
    H-->>T: 位姿、地图与新观测
    T->>H: 查询记忆后调用占用图导航
    H-->>T: 轨迹与执行反馈
  end
  H-->>S: 回合产物与评测输入
```

## 工程实践与局限

- [官方源码](../../sources/repos/zju3dv-supernav-1-5.md)有仿真、成对回合与 Go2 部署入口；两个版本共用命令名，应装在不同环境。源码可获取，许可并非无条件使用。
- 先固定场景、推理模型、时间预算与成功半径，再比较单时段及换起点的结果。真机应另验地图标定、重定位稳定性和失效停车；项目演示不能证明长期部署可靠性。

## 关联页面

- [SuperNav v1](./paper-supernav-agentic-navigation.md)：对照视觉点接口与工具层。
- [视觉–语言导航](../tasks/vision-language-navigation.md)：把文本目标转成可执行的移动目标。
- [A* 路径搜索](../methods/a-star.md)：仿真中在占用代价栅格内求全局路径，随后再转换为离散动作。
- [SLAM](../overview/navigation-slam-autonomy-stack.md)：定位与建图是空间记忆的底座。
- [导航纵深路线](../../roadmap/depth-navigation.md)：从语义地图读到跨时段目标复用。

## 参考来源

- [论文原文归档](../../sources/papers/supernav_1_5_arxiv_2611_29912.md)
- [官方项目页归档](../../sources/sites/supernav-1-5.md)
- [固定版本官方源码归档](../../sources/repos/zju3dv-supernav-1-5.md)

## 推荐继续阅读

- [SuperNav-1.5 源码使用说明](https://github.com/zju3dv/SuperNav/tree/main/SuperNav_v1_5)
- [HabitatGS-Benchmark](https://huggingface.co/datasets/yyh929/HabitatGS-Benchmark)
