---
type: entity
project_id: egolive
tags: [paper, dataset, egocentric, ego-survey, embodied-ai, jd]
status: complete
updated: 2026-12-21
arxiv: "2604.23570"
project: "https://research.joyai.com/egolive"
summary: "京东 EgoLive 用头戴双目和惯性传感器记录 1,680 小时真实作业，自动标注手部轨迹、深度与子任务指令。论文评估了标注质量，未测试机器人成功率。"
original:
  - ../../sources/papers/ego_survey_02_egolive.md
  - ../../sources/sites/egolive.md
sources:
  - ../../sources/papers/ego_survey_02_egolive.md
  - ../../sources/sites/egolive.md
  - ../../sources/blogs/wechat_embodied_ai_lab_ego_9_papers_survey.md
  - ../../sources/papers/ego_9_papers_catalog.md
related:
  - ../overview/ego-9-papers-technology-map.md
  - ../overview/ego-category-01-data-collection.md
  - ./paper-joyai-ra-05.md
  - ./joyai.md
  - ../methods/robot-learning-data-pipelines.md
  - ../methods/visual-3d-reconstruction.md
---

# EgoLive｜真实作业中的第一视角操作数据集

## 一句话定义

EgoLive 用头戴式双目相机记录家政、零售、药房等场景中的人类操作，再把画面转换成带有手部轨迹、场景深度和分步指令的示范数据。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| RGB | Red, Green, Blue | 双目相机采集的彩色图像 |
| IMU | Inertial Measurement Unit | 惯性测量单元，辅助估计头戴相机的运动 |
| SLAM | Simultaneous Localization and Mapping | 同步定位与建图，用于恢复相机轨迹 |
| LLM | Large Language Model | 大语言模型，论文用它评判生成描述与参考描述是否一致 |

## 核心信息

| 字段 | 内容 |
|---|---|
| 机构 | 京东探索研究院（Joy Future Academy），[具身智能团队](./joyai.md) |
| 原文 | [EgoLive: A Large-Scale Egocentric Dataset from Real-World Human Tasks](https://arxiv.org/html/2604.23570v1)，2026-04-26 提交 v1 |
| 规模 | 1,680 小时，65,866 段，346 个任务，每段通常 1–3 分钟 |
| 采集装置 | JoyEgoCam，双目 RGB 每眼 2160 × 2160、60 帧/秒，IMU 200 Hz，记录触发时间戳与标定参数 |

## 为什么重要

以整理床铺为例，“整理被子”可以指展开，也可以指折叠。要让机器人从视频学会这两种动作，需要分清哪只手抓住哪个角、双手怎样移动、动作何时结束。EgoLive 把这些问题拆成对齐在同一时间轴上的几何、手物交互和语言标注，可分别检查每种监督信号的质量。

## 流程总览

```mermaid
flowchart TD
    A["JoyEgoCam 双目视频、标定与时间戳"] --> B["左右视图分离、校正"]
    B --> C["HaMeR 单目估计手部参数"]
    C --> D["双目投影约束优化三维关键点"]
    B --> E["ORB-SLAM3 相机定位"]
    I["同步 IMU"] --> E
    D --> F["对齐手腕、手关节与相机运动"]
    E --> F
    B --> G["FoundationStereo 深度图"]
    B --> H["手和交互物体检测、BoT-SORT 跟踪"]
    H --> J["SAM2 分割掩码"]
    H --> K["按交互切分子任务"]
    K --> L["Qwen3-VL-32B 生成分步指令"]
    F --> M["带几何、运动与语义标注的示范"]
    G --> M
    J --> M
    L --> M
```

依据论文 §3.1–3.2、图 3。手部重建先从各视角估计 MANO 手部模型参数，再优化三维关键点，使其投影与左右画面吻合。另一路用双目图像估计 1152 × 1152 的深度图。语言标注以约 1–20 秒的子任务片段为单位，描述用手、物体和动作。

## 工程实践

- **几何检查**。相机随头部移动，ORB-SLAM3 以左相机首帧为起点。重用轨迹时先核对参考系与时间戳，再将手部关键点投回左右图像检查遮挡和漂移。
- **语义检查**。可按场景和动作频次分层抽样，逐段核对左右手、物体属性和动作方向。尤其检查“展开”与“折叠”这样使用同一物体、动作含义相反的片段。
- **数据获取**。截至 2026-12-21，[官网](https://research.joyai.com/egolive)称数据开源，但「模型下载」指向需登录的[京东云数据商城](https://robotdata-market.jdcloud.com/console/market)。[京东 Hugging Face 目录](https://huggingface.co/datasets/jdopensource/egolive/tree/8beabc58aaa45a7b054b3504688b46a2235d8c61)仅见配置和数据卡元信息。未核实商城的全量下载权限和许可。

## 源码运行时序图

**不适用**。项目页和论文未提供可运行的官方采集、自动标注或评测代码。上图按论文描述梳理数据流。

## 与其他数据集的对比及精度评测

论文 §3.3 用指令词频和图像特征分布对照 EgoDex 与 Xperience-10M。作者观察到 EgoLive 的语义覆盖更广，但三者的采集时长不同。若要比较同一类操作的标注质量，可先固定物体、距离与遮挡程度，再对照手部轨迹和指令。覆盖的作业类型多，不能单独证明这些标注更准。

### 精度与证据范围

| 问题 | 论文证据 | 适用范围 |
|---|---|---|
| 手部位置有多准 | 图 7–8 展示二维关键点贴合与三维骨架在点云中的对齐 | 定性示例，未给出全库关节位置平均误差 |
| 深度有多准 | 表 2 的标定板在 0.5、0.7、0.9、3.5 m 处，深度平均误差依次为 3.059、3.045、5.381、18.035 mm | 约 3 mm 只适用于特定近距离标定条件 |
| 指令是否可信 | 表 3 由 LLM 对照参考文本评判手、物体、动作和整体一致性。例 4 认对双手与被子，却把展开写成折叠 | 仅列四例，未报告总体准确率 |

## 结论

EgoLive 提供了学习真实工作步骤的多模态示范，是否能提升机器人操作能力还要通过下游实验验证。

- 做近距离操作时，按实际工作距离复核深度误差，并单独测量手部跟踪误差。
- 用语言标签筛选数据时，分别统计手、物体、动作的错误，避免把物体识别正确当成整段操作正确。
- 评估迁移收益时，固定机器人训练数据和测试任务，比较加入人类示范前后的真机表现。

## 局限与风险

人手轨迹转为机器人控制指令仍需本体映射与可达性检查。论文没有报告闭环机器人成功率。[JoyAI-RA 0.5 的后续报告](https://arxiv.org/html/2608.05674v1#S5.SS4.SSS1)使用超过 20,000 小时的自采 EgoLive 数据，不能据此推算本篇 1,680 小时版本的下载规模或单独带来的策略增益。

## 关联页面

- [机器人学习数据管线](../methods/robot-learning-data-pipelines.md)与[视觉三维重建流程](../methods/visual-3d-reconstruction.md)分别讨论同步与三维几何检查。
- [京东具身智能团队](./joyai.md)与[JoyAI-RA 0.5](./paper-joyai-ra-05.md)说明这些人类示范怎样参与策略训练。
- [Ego 9 篇技术地图](../overview/ego-9-papers-technology-map.md)将本文列为第 02 篇，归入[数据采集](../overview/ego-category-01-data-collection.md)。选型可对照[具身数据纵深路线](../../roadmap/depth-embodied-data.md)的采集与标注阶段。

## 参考来源

- [EgoLive v1 论文全文核对](../../sources/papers/ego_survey_02_egolive.md)
- [项目页与数据获取核对](../../sources/sites/egolive.md)
- 早期策展入口见[具身智能研究室导读](../../sources/blogs/wechat_embodied_ai_lab_ego_9_papers_survey.md)和[九篇总表](../../sources/papers/ego_9_papers_catalog.md)。

## 推荐继续阅读

对照[原文 §4 的三类评测](https://arxiv.org/html/2604.23570v1#S4)，再从[人形机器人身体系统栈](../overview/humanoid-rl-motion-control-body-system-stack.md)检查目标本体可执行的动作范围。
