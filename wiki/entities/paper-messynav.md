---
type: entity
project_id: messynav
tags: [paper, navigation, evaluation, mobile-manipulation, stanford, berkeley]
status: complete
updated: 2026-12-21
arxiv: "2611.07417"
project: https://messynav.github.io/
related:
  - ../concepts/simulation-evaluation-infrastructure.md
  - ../tasks/vision-language-navigation.md
  - ../tasks/manipulation.md
  - ../entities/navigation2.md
  - ../overview/embodied-station-2026-11-06-20-papers-technology-map.md
sources:
  - ../../sources/papers/messynav_arxiv_2611_07417.md
  - ../../sources/sites/messynav.md
  - ../../sources/blogs/wechat_embodied_station_20_papers_curobov2_fast_halo_humanwam_2026-11-06.md
original:
  - ../../sources/papers/messynav_arxiv_2611_07417.md
summary: "MessyNav 先用 VLM 判断眼前这件障碍物能不能、该不该挪，再调用 Nav2 与机械臂原语清障；定量真机 10/15，纯 VLM 规划 6/15。"
---

# MessyNav：通过操作障碍物实现杂乱环境中的零样本导航 | MessyNav: Zero-Shot Navigation via Manipulation in Messy Environments

## 一句话定义

给轮式机械臂一个世界坐标目标，MessyNav 先看前向 RGB，判断眼前哪件障碍物可以、也适合挪动，再决定绕开、抓起或侧推；[Nav2](../entities/navigation2.md) 仍负责底盘导航。

## 英文缩写速查

| 缩写 | 英文全称 | 本文含义 |
|---|---|---|
| VLM | Vision–Language Model | 判断物体可供性、输出高层计划，或定位视觉目标。 |
| RGB-D | Red, Green, Blue and Depth | 近场用彩色图像定位，再借深度转成三维坐标。 |
| LiDAR | Light Detection and Ranging | 为 FAST-LIO 定位及 Nav2 占用代价地图提供点云。 |
| pp | Percentage points | 比较两个百分率的百分点差，不是相对增长率。 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 机构 | 斯坦福大学（Stanford University）、加州大学伯克利分校（UC Berkeley）。 |
| 作者与会议 | Kenneth Llontop、Cherie Ho、Dylan Zhou、Anuva Banwasi、Priya Sundaresan、Carlota Parés-Morlans、Jeannette Bohg；CoRL 2026。 |
| 原文 | [arXiv v1（2026-11-05）](https://arxiv.org/abs/2611.07417v1) · [官方项目页](https://messynav.github.io/)。 |

## 为什么重要

经典几何避障能判断空间够不够，却不知道推车上是否放着玻璃杯。反过来，「有轮子的车都可推」也不靠谱。MessyNav 把**某一件物体在当前场景里能不能挪**从规划器中拆出来，使错误能按可供性、计划、定位和执行分开定位。它和[视觉–语言导航](../tasks/vision-language-navigation.md)的共同点是语义接地，但这里目标是给定坐标，并不评测指令路线跟随；机械臂[操作](../tasks/manipulation.md)用于清路，而不是完成取物订单。

## 核心机制

1. **先判断能不能、该不该。** 输入前向 RGB 和任务说明；用同一个 VLM 先后判断机械可行性和物体/场景风险。输出按物体实例记录的交互标签及安全、易碎或不可移动属性（附录 B.2 的字段为 `mobility`、`interaction`）。推车与其上容易倾倒的东西可作为一个整体判断。夹爪负载 3 kg 等是提示条件，不是实时称重或物理强制门控。
2. **再决定哪些物体真的要动。** 第二次 VLM 查询读取前向 RGB、目标坐标和上述标签，输出有序原语清单。世界坐标可直接交给 `move_to_nav2(x,y)`；任务也可写成物体名加相对偏移，或调用 `pick_up_entity`、`swipe_left`、`swipe_right`。避开并非另一条电机动作。附录 B.3 的规划输出允许说明对属性判断的改写，不能把第一阶段当作不可绕过的安全检查。
3. **执行时才把物体名称落到三维。** 物体相对导航用视觉指点；抓取用指点定抓点、分割点云主轴定朝向；侧扫用分割点云估接近位置。Gemini 2.5 Pro 优先看臂侧相机，找不到再回退底盘前向相机；像素、深度、相机内参及机器人位姿用于反投影和坐标变换。坐标导航可以绕开这一语言接地支路。
4. **控制分工。** 前两次查询均用 Gemini 3 Flash Preview（`thinking=minimal`）。TidyBot++ 的 7 自由度 Kinova 臂执行开环抓取/侧扫，全向底盘走 Nav2 的几何避障；Unitree L2 LiDAR → FAST-LIO → 投影占据栅格/代价地图。论文的占据地图为 0.05 m/格、30 m × 30 m，最大激光测距设 10 m。双 ZED 2 相机分担规划与定位。上述是论文实现，不是通用配置要求。

### 方法流程图

```mermaid
flowchart LR
  RGB["前向 RGB + 世界坐标目标"] --> Reason["可供性判断：物理能动且语义适合"]
  RGB --> Plan["任务规划：选要清理的障碍并排原语"]
  Reason -->|"实例标签及属性"| Plan
  Plan -->|"直接坐标"| Nav["Nav2 导航"]
  Plan -->|"物体名 + 原语"| Ground["视觉指点或分割 + 深度反投影"]
  Camera["臂侧优先，前向相机回退；机器人位姿"] --> Ground
  Ground -->|"三维位置及偏移"| Nav
  Ground -->|"抓点、朝向或侧扫接近点"| Arm["机械臂抓取或侧扫"]
  Lidar["LiDAR + FAST-LIO + 代价地图"] --> Nav
  Nav --> Base["全向底盘"]
```

## 源码运行时序图

**不适用（尚无公开可运行实现）。** 作者页列出方法和真机媒体，未找到 MessyNav 的机器人程序或评测数据下载。网页可供性演示与 Nav2 等依赖不是该系统的部署入口；上图是论文模块图。

## 工程实践

- 交接记录至少保留原始物体标签、规划器改写、执行原语、接地点和最终结果，才能区分「不该推」「推错位置」和「推了没清路」。
- 迁移到其他底盘时，先重标夹爪负载、最大开口、车体占地和可用原语。附录 B.3 的 8.5 cm 开口、0.8 m × 0.8 m 占地、约 0.6 m 操作接近距离是此作者平台的提示参数，不是验收标准。
- 在同一批图像和目标上先比较两阶段与单阶段的计划，再检查实物条件下是否成功清路。不要混用人工计划通过率、真机到达率和含云推理等待的用时。

## 实验评测与对比

| 评测口径 | MessyNav | 对照与限定 |
|---|---|---|
| 实例可供性分类（表 1、7） | 186/217（85.7%）；简单 101/112，复杂 85/105 | 100 张图、14 地点，只用于评测。已知类别表的 oracle 简单 106/112、复杂 38/105、整体 144/217（66.4%）。收益集中于复杂语境。 |
| 定量端到端真机（表 2、8） | 10/15（67%） | 只用 VLM 规划 6/15（40%），固定可供性表+规划器 4/15，纯高度规则 2/15。4 方法合计 60 次；两处均为室内，户外是真机定性展示。表 8 列 14 项需要侧扫、1 项无需互动，不拿这组数字衡量抓取泛化。 |
| 离线计划（表 3、附录 E） | 62.4% vs 55.4%，增加 7.0 个百分点 | 55 场景、5 环境，每方法 15 轮、共 825 份计划；人工假定低层完美执行。配对检验以每轮为单位（95% CI +3.8 至 +10.2 个百分点）；夜间反而落后：29.2% vs 44.2%。 |

- 真机成功同时要求到达且无不安全交互。45.8 s 只统计成功试验的执行时间，不包含 VLM 查询；不是端到端响应延迟。正文的 27 个百分点按报告的 67% 和 40% 表述，不是相对提升 27%。
- 附录 D.4：相对只用规划器，规划失败由 7 次降至 2 次；剩余执行错误可来自模型把抓/推点指到推车内部的空处。可供性正确不等于空间接地正确。

## 结论

先判断障碍物能否安全挪动，再计划怎么清路，能降低本实验中的不当交互；这不替代三维定位或接触控制。

1. 要比较可供性模块，优先选同类物体、不同语境的成对用例，而不是只用明显的空推车。
2. 真机记录分开写：不安全计划、指点/深度落空、原语失败和合法到达；不要只留一个到站率。
3. 弱光作为独立分组，合计结果不能覆盖夜间回退。
4. 若用于实际产品，另做感知置信度、接触后确认和失败恢复的测试；论文并未实现这些闭环。

## 局限

- `zero-shot` 指不为所测任务/新场景训练或微调；仍依赖预训练 VLM、机器人约束提示和手工动作原语，不是跨任意机器人即插即用。
- 底盘有几何避障，机械臂原语却开环；无持久记忆，不能复用失败经验。显式可供性也不是物理安全保证。
- 已通读 arXiv v1 正文与附录 A–E，对照项目 PDF；公开文稿与演示不等于代码、逐次日志或完整基准工件。未运行真实机器人或复现指标。

## 关联页面

- [视觉–语言导航](../tasks/vision-language-navigation.md)：语义判断如何落到导航接口。
- [机器人操作任务](../tasks/manipulation.md)：用抓取和侧扫改变可通行空间。
- [Navigation2](./navigation2.md)：LiDAR 代价地图、路径规划与底盘执行。
- [仿真评测基础设施](../concepts/simulation-evaluation-infrastructure.md)：区分人工审计划与真机试验。
- [导航纵深 Stage 5](../../roadmap/depth-navigation.md#stage-5-进阶方向)：导航–操作联合方向。
- [具身智能小站原有收录入口](../overview/embodied-station-2026-11-06-20-papers-technology-map.md) · [具身模型评测选型](../queries/embodied-eval-benchmark-selection-loop.md)。

## 参考来源

- [原文归档：PDF、HTML 与附录核对](../../sources/papers/messynav_arxiv_2611_07417.md)。
- [作者项目页归档：公开演示和代码/数据边界](../../sources/sites/messynav.md)。

## 推荐继续阅读

- [论文 §4 和附录 B](https://arxiv.org/html/2611.07417v1#S4)：核对两个 VLM 接口、像素字段和 Nav2 的执行边界。
- [附录 D、E](https://arxiv.org/html/2611.07417v1#A4)：核对真机场景明细、失败类型和人工离线评测协议。
