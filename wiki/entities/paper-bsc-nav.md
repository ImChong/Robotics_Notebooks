---
type: entity
project_id: bsc-nav
arxiv: "2508.17198"
project: https://www.nature.com/articles/s41467-026-74358-5
code: https://github.com/Heathcliff-saku/BSC-Nav
tags: ["tsinghua", "buaa", "navigation", "spatial-memory", "embodied-ai"]
status: complete
updated: 2026-12-29
summary: "BSC-Nav 从 RGB-D 和位姿构建可跨任务复用的地标记忆与体素认知地图，由工作记忆检索候选坐标再交低层导航；类脑启发不是 JEPA 或端到端运动策略。"
original:
  - ../../sources/papers/bsc_nav_arxiv_2508_17198.md
sources:
  - ../../sources/papers/bsc_nav_arxiv_2508_17198.md
  - ../../sources/repos/bsc-nav.md
  - ../../sources/sites/bsc-nav.md
related:
  - ../methods/robot-navigation-workflow.md
  - ../concepts/embodied-semantic-cognitive-map.md
  - ../tasks/zero-shot-object-navigation.md
---
# BSC-Nav（类脑结构化空间记忆导航）

正式出版标题为 *Brain-inspired spatial intelligence for embodied agents*，Nature Communications 17:8061；arXiv 题名 *From reactive to cognitive* 对应同一工作。

## 一句话定义

BSC-Nav 从 RGB-D 和位姿构建可跨任务复用的地标记忆与体素认知地图，由工作记忆检索候选坐标再交低层导航；类脑启发不是 JEPA 或端到端运动策略。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| RGB-D | Red Green Blue and Depth | 彩色和深度观测 |
| MLLM | Multimodal Large Language Model | 多模态语言目标推理 |
| SPL | Success weighted by Path Length | 路径长度加权成功率 |

## 核心信息

| 项 | 内容 |
|---|---|
| 作者 | Shouwei Ruan、Liyuan Wang、Caixin Kang、Qihui Zhu、Songming Liu、Xingxing Wei、Hang Su |
| 机构 | 清华大学、北京航空航天大学 |
| 论文版本 | Nature Communications 17:8061 · 2026-06-27 · DOI 10.1038/s41467-026-74358-5 |
| 代码 | [官方仓库](https://github.com/Heathcliff-saku/BSC-Nav) |
| 许可 | sim 分支未见独立 LICENSE，代码公开不等于授权开源；正式论文 CC BY-NC-ND 4.0 |

## 为什么重要

BSC-Nav 从 RGB-D 和位姿构建可跨任务复用的地标记忆与体素认知地图，由工作记忆检索候选坐标再交低层导航；类脑启发不是 JEPA 或端到端运动策略。 这一设计应与直接输出实时关节控制或生成未来像素的模型区分，部署时需核对真实输入输出、评测条件与系统时延。

## 核心原理

地标存类别、3D 世界坐标、检测置信度、GPT-4o 场景描述；DINOv2 patch feature 经深度和位姿反投影进体素地图，surprise-driven update 对新信息优先保留。工作记忆把文字目标经描述补全/Stable Diffusion 3.5 想象视觉模板再编码，和记忆 feature cosine 检索并 DBSCAN 聚类，融合候选置信和距离排序；到达后 360° 扫描 + CLIP 找最佳视角 + GPT-4o 验证。模拟 Habitat shortest path 使用场景 mesh，物理 A* occupancy + TEB 连续底盘速度，GPT-o3 用于分解长指令。

### 流程总览

```mermaid
flowchart LR
  n0["RGB-D 与世界位姿"] --> n1["地标记忆与体素认知图"]
  n1["地标记忆与体素认知图"] --> n2["文本或图像目标"]
  n2["文本或图像目标"] --> n3["工作记忆候选查询"]
  n3["工作记忆候选查询"] --> n4["低层路径规划与执行"]
  n4["低层路径规划与执行"] --> n5["目标验证及记忆更新"]
```

## 导航评测与地标记忆消融对比

正式文：8,195 episodes、62 场景、Habitat OGN/OVON/TIN/IIN；OGN HM3D/MP3D SR 78.5%/56.5%；补充表3 IIN SR/SPL=71.4%/57.2%，TIN=44.9%/32.5%；正式摘要将实例导航 SPL 写为 17.6%→44.9%，与表3 TIN 的 SR 数字相同，尚不能确认这一 SPL 口径。VLN-CE R2R 零样本 1000 指令，正文、补充表4及 Source Data 的 Figure 4a 工作表均写 SR 38.5%、SPL 53.1%，而标准同样本 SPL≤SR；不是只靠猜测调换两个数字，也不作为标准 SPL 排名。补充表1 的 MP3D landmark-only 49.4/54.7 与部分分项表也有同类问题。

真机 2 层约200m²，75 episodes（3 类×5 目标×5 起点），主文写平均路径23.4m，但补充表7逐回合实际执行距离复算35.04m（两口径未解释）；补充表6和 Source Data Figure 5e 按严格 <1.0m 成功：OGN 19/25、TIN 19/25、IIN 23/25，合计61/75=81.33%，IIN 4/5 目标全成功。补充表9 landmark-only TIN 13/25，相比完整19/25。表7/8逐回合距离除以时间再均值得0.7614m/s，与正文0.76m/s一致。补充表13列配置速度0.2m/s 与统计执行速度口径不同，未独立核实电机实际速度。正式 Methods 称主机低中频更新约10Hz、底盘定位控制 >30Hz；高层云端多模态模型低频异步调用，并非 10Hz 大模型推理。

上述实验均为作者报告，未独立复现。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant P0 as objnav_benchmark.py
  participant P1 as VoxelTokenMemory
  participant P2 as GESObjectNavRobot retrieval
  participant P3 as execute_path
  participant P4 as handle_succeed_check
  P0->>P1: 请求 / 输入
  P1->>P2: 编码或检索
  P2->>P3: 批量推演或执行
  P3->>P4: 返回候选或验证
  P4-->>P0: 返回结果
```

该图根据公开运行入口与关键实现路径绘制，未实际执行完整 benchmark。

### 真实部署入口（phy 分支）

```mermaid
sequenceDiagram
  participant U as Agent_client.py
  participant N as NavAgent
  participant M as Memory
  participant C as RobotNavigationController
  participant H as Robot HTTP API
  U->>N: 文字或图像目标
  N->>M: 读取预建记忆并检索候选
  M-->>N: 三维候选
  N->>C: 地图坐标目标
  C->>H: run_realtime_task
  H-->>C: 导航状态与定位反馈
  C-->>N: 到达或超时
  N-->>U: 目标验证结果
```

## 工程实践

sim 分支 create_memory_for_dataset.py 调用 VoxelTokenMemory 建立布局，objnav_benchmark.py/BSCAgent.py 的 GESObjectNavRobot.working_memory_retrival、long_term_memory_retrival、execute_path、handle_succeed_check 对应候选检索、路径执行和目标核验。真实分支 phy（467466ef685d9b31f5a4f95f20fe9d69baf8f400）已有独立完整 README、Agent_client.py、Agent.py、lowlevel.py、memory_creater.py；sim README 的物理复现 TODO 滞后。phy README 指定 AgileX Ranger-mini 3.0、D435i、RTX4090、预先人工遥控建 LiDAR occupancy map 和 RGB-D/pose 记忆；在线 CLI 复用离线内存，用户需自行确认真实机器人坐标、外参、网络、模型与 API 密钥。lowlevel.RobotNavigationController.nav_to_point 调 HTTP API 发送目标、按反馈检查距离/稳定时间；不是自行实现 A*/TEB 求解器。未实际运行真机。

## 局限与风险

不具备无需探索的零样本定位保证；地图需要 RGB-D、位姿、初次扫描时间与可靠坐标。phy README 明确记忆构建为人工遥控预扫场景，在线导航阶段复用记忆；模拟 shortest-path 使用 mesh 几何，真机对照不同低层机制，不宜把高层检索效率当成无地图在线控制。正式版正文、正式 Supplementary Information 19页（表1–13、图1–5、提示模板）及 Source Data 九个工作表已获取核对，数值矛盾在上文保留。补充视频1–10 的正式说明已读，视频文件未逐个下载观看。

## 结论

BSC-Nav 从 RGB-D 和位姿构建可跨任务复用的地标记忆与体素认知地图，由工作记忆检索候选坐标再交低层导航；类脑启发不是 JEPA 或端到端运动策略。

- 脑启发的是可检索空间记忆，不是生物神经机制的实现证明。
- 低层控制频率与 VLM 语义推理频率必须分开。
- 对照任务 SR、标准 SPL、离线探索成本和真机情况，勿把作者不一致指标直接排名。

## 关联页面

- [robot-navigation-workflow](../methods/robot-navigation-workflow.md)
- [embodied-semantic-cognitive-map](../concepts/embodied-semantic-cognitive-map.md)
- [zero-shot-object-navigation](../tasks/zero-shot-object-navigation.md)

- [对应纵深路线](../../roadmap/depth-navigation.md)

## 推荐继续阅读

- [神经科学前沿十问（2026）](./neuroscience-frontier-ten-questions.md)：关注神经编码与类脑智能研究议程；不是 BSC-Nav 的实验依据，原始十问材料待补。
- [原论文](https://arxiv.org/abs/2508.17198)
- [官方项目页](https://www.nature.com/articles/s41467-026-74358-5)
- [官方实现](https://github.com/Heathcliff-saku/BSC-Nav)

## 参考来源

- [论文归档](../../sources/papers/bsc_nav_arxiv_2508_17198.md)
- [官方仓库核查](../../sources/repos/bsc-nav.md)
- [项目页核查](../../sources/sites/bsc-nav.md)
