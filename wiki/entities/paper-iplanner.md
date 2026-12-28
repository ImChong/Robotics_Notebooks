---
type: entity
project_id: iplanner
arxiv: "2302.11434"
venue: RSS 2023
project: https://sairlab.org/iPlanner/
code: https://github.com/leggedrobotics/iPlanner
tags: [paper, local-planning, navigation, depth, self-supervised-learning, quadruped]
status: complete
updated: 2026-12-28
summary: "以离线可微代价地图提供任务级监督，训练深度图至局部路径的网络，在线无需该训练地图。"
original: ../../sources/papers/iplanner-arxiv-2302-11434.md
sources:
  - ../../sources/papers/iplanner-arxiv-2302-11434.md
  - ../../sources/sites/iplanner.md
  - ../../sources/repos/iplanner.md
related:
  - ../methods/robot-navigation-workflow.md
  - ../methods/smooth-navigation-path-generation.md
---

# iPlanner：Imperative Path Planning（RSS 2023）

[正式论文](https://roboticsproceedings.org/rss19/p064.html) · [arXiv](https://arxiv.org/abs/2302.11434v3) · [项目页](https://sairlab.org/iPlanner/) · [ETH 源码](https://github.com/leggedrobotics/iPlanner) · [SAIR 源码](https://github.com/sair-lab/iPlanner)

## 一句话定义

利用训练期间的可微障碍代价地图，将单帧深度与机器人局部目标映射为路径关键点及风险分数，直接通过任务损失训练网络而非模仿专家轨迹。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| IL | Imperative Learning | 命令式任务目标驱动学习，此处不是 Imitation Learning |
| BLO | Bi-Level Optimization | 双层优化 |
| ESDF | Euclidean Signed Distance Field | 欧氏符号距离场 |
| SPL | Success weighted by Path Length | 路径长度加权成功率 |
| BCE | Binary Cross Entropy | 二元交叉熵 |

## 核心信息

- 作者 Fan Yang、Chen Wang、Cesar Cadena、Marco Hutter；ETH Zürich Robotic Systems Lab 与纽约州立大学布法罗分校 Spatial AI and Robotics Lab。
- RSS 2023，DOI 10.15607/RSS.2023.XIX.064；arXiv v3 2023-05-24。
- 输入单帧前向深度图、局部目标三维位置；输出局部路径及风险预测，不直接输出电机目标。代码 MIT；预训练模型需另行下载且 README 明确未适配真实数据。

## 为什么重要

经典感知、建图、搜索的多模块延迟与误差可能累积。iPlanner 将环境几何作为训练时的可微监督，部署仅以当前深度和目标推理路径，兼顾计算效率与未见布局泛化。训练仍需有位姿的深度数据、离线重建及代价地图，不是凭任意未标定图像即可学习。

## 核心原理

1. ResNet-18 深度编码器提取空间特征，目标三维坐标经线性层扩展到相同空间维度；卷积和 MLP 预测关键点及 sigmoid 风险值。
2. 论文以自然边界三次样条连接关键点，用近似下层最优解代替迭代求解完整轨迹优化。训练期间将轨迹点变换到离线地图坐标，查询经平滑的 ESDF 障碍代价。
3. 论文总代价为障碍、目标终点距离和时段路径长度均匀性三项的加权和，再加由轨迹碰撞标签监督的 BCE 风险损失。通过样条、代价查询和网络直接反传。当前公开实现增加地面高度损失，目标损失采用 log(1+距离)，风险标签仅考虑设定前视距离内的障碍代价，不与论文公式逐项等同。
4. 实际源码的样条是以相邻割线梯度均值作切向量的分段三次 Hermite 插值，并非显式解论文描述的自然边界三对角系统。插值可微，不等于硬约束、全局搜索或严格动力学可行性证明。
5. 部署不查询训练代价地图；论文风险分数小于 0.5 才执行路径，公开 ROS 节点额外考虑前向路径及多帧风险缓冲。局部障碍可能造成死锁；低风险分数不是形式化安全证明。

## 流程总览

```mermaid
flowchart TD
  A["深度图"] --> B["ResNet-18 感知"]
  G["机器人坐标系目标"] --> C["目标与感知融合"]
  B --> C
  C --> K["关键点与风险预测"]
  K --> S["可微三次轨迹插值"]
  S --> P["局部路径"]
  P --> T["独立路径跟踪器"]
  M["训练期离线代价地图"] --> L["任务级代价与 BCE"]
  S --> L
  K --> L
  L --> U["反向传播更新网络"]
  U --> B
```

## 源码运行时序图

```mermaid
sequenceDiagram
  participant D as 深度与目标 ROS 回调
  participant N as iPlanner 节点
  participant A as iPlanner Algo
  participant P as PlannerNet
  participant S as TrajOpt
  participant T as 路径跟踪器
  D->>N: 深度与局部目标
  N->>A: plan(image, goal)
  A->>P: 处理后的深度与目标
  P-->>A: 关键点与 fear
  A->>S: TrajGeneratorFromPFreeRot
  S-->>A: 插值后的轨迹
  A-->>N: 关键点、路径、风险
  N->>N: 前向路径与风险缓冲检查
  N->>T: 发布 Path 与风险相关路径
```

## 实验与评测

正式论文表 I，SPL 是路径长度加权成功率，不是直接把百分比当实际成功次数。

| 方法 | Forest | Garage | Indoor | Matterport3D | 总体 SPL |
|---|---:|---:|---:|---:|---:|
| 经典运动基元，360° LiDAR | 95.09 | 89.42 | 85.82 | 74.18 | 86.13 |
| 监督学习 | 65.58 | 46.70 | 50.03 | 28.87 | 47.80 |
| RL，摄像头下倾 | 95.08 | 69.43 | 61.10 | 59.24 | 71.21 |
| iPlanner，同权重下倾 | 95.66 | 73.49 | 68.87 | 76.67 | 78.67 |
| iPlanner，前向 | 96.37 | 88.85 | 90.36 | 82.51 | 89.52 |

前向版本相对监督、RL 的总体 SPL 提升约 87%、26%（非百分点）。表 II 笔记本 RTX 3080 上规划 5.9±0.4 ms，经典 24.9±4.2 ms，RL 3.6±0.3 ms；ANYmal 上 Jetson Orin 为 11.4±0.6 ms。仿真输入相机 15 Hz，延迟不等于整机控制周期。训练使用约 2 万仿真深度图与 1 万真机深度图，单 3090 Ti 约 20 小时/100 epoch；4 小时/20 epoch 已有较高仿真表现。论文报告 5 cm 标准差定位噪声对地图法的不利影响。ANYmal+D435 实机展示室内外、楼梯、静态及动态障碍，目标由人工逐个给定；未给出可推广的真机成功率或重复次数，非纯仿真训练零样本。

## 与其他工作对比

经典路径方法可利用全局地图与全向感知，但维护地图和搜索有额外代价；iPlanner 不依赖部署时训练地图，却受单视野与局部规划限制。与 RL 的随机采样训练不同，离线地图直接提供梯度；不能理解为完全不需要环境信息。

## 工程实践

- ETH 官方固定提交 4a8d823ff9d09c3f626b727e7e00484b38f80d49；SAIR 对应 53c53c245a63b320b67180c044d40e145f47f0b0，多个核心推理文件 blob 一致而训练入口及 README 不同，不能默认整个版本一致。
- ROS Noetic / Ubuntu 20.04，另需 Gazebo 环境及独立跟踪器；默认网络 5 个三维关键点，插入局部原点按 0.1 参数间隔插值理论 51 点。vehicle_sim.yaml 主频 15 Hz，不是策略推理 GPU 的倒数。
- 模型权重位于外部 Google Drive，不在仓库；未验证下载或加载，不使用任意来源的序列化模型。
- 固定源码的 planner_net、traj_cost、traj_opt 共三个 Python 文件 AST 解析成功；未装 PyTorch/PyPose/ROS，未作模型推理、训练、Gazebo 或实机复现。

## 局限与风险

单帧深度受照明、反光、遮挡和视野限制；局部最低点可令机器人停滞，风险学习无严格保证。机器人坐标目标可以不依赖全球定位，但世界系目标仍须坐标变换。真实系统需外部跟踪控制器、可靠的感知质量与额外碰撞/安全验证。

## 结论

iPlanner 是训练期用显式几何监督、部署期用单帧深度推理局部路径的实用折中。最有价值的是可微任务代价，而不是仅靠网络消除建图、控制或安全约束的必要性。

## 关联页面

- [机器人导航工作流](../methods/robot-navigation-workflow.md)
- [平滑导航路径生成](../methods/smooth-navigation-path-generation.md)

## 参考来源

- [正式论文归档](../../sources/papers/iplanner-arxiv-2302-11434.md)
- [项目页归档](../../sources/sites/iplanner.md)
- [源码归档](../../sources/repos/iplanner.md)

固定源码 traj_opt.py 的三次样条基函数系数提取后，端点函数值与一阶导数 4 项数值断言通过；未在 PyTorch 执行。

## 推荐继续阅读

- [RSS 正式论文](https://roboticsproceedings.org/rss19/p064.html)
- [官方源码](https://github.com/leggedrobotics/iPlanner)
