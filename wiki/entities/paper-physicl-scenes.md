---
type: entity
project_id: physicl-scenes
tags: [paper, dataset, simulation, mobile-manipulation, tum]
status: complete
updated: 2026-12-10
arxiv: "2611.33137"
project: "https://liu115.github.io/physicl-scenes/"
summary: "艺术家构建的 6,499 个度量尺度场景，连接 PBR 视觉监督、部件级语义及可碰撞资产，支持移动取放与跨域感知研究；完整数据尚待发布。"
original: ../../sources/papers/physicl_scenes_arxiv_2611_33137.md
sources:
  - ../../sources/papers/physicl_scenes_arxiv_2611_33137.md
  - ../../sources/sites/physicl_scenes.md
related:
  - ../methods/visual-3d-reconstruction.md
  - ../tasks/manipulation.md
  - ../methods/vla.md
  - dataset-hssd.md
title_en: "Physicl Scenes: An Artist-created 3D Dataset for Learning Perception and Action"
---

# Physicl Scenes：面向感知与动作学习的人工制作 3D 场景数据集

**Physicl Scenes: An Artist-created 3D Dataset for Learning Perception and Action** · Yueh-Cheng Liu 等 · [arXiv:2611.33137v1](https://arxiv.org/abs/2611.33137v1)

## 一句话定义

Physicl Scenes 把艺术家建模的室内外场景、可控光照和物体部件级语义转成可渲染、可模拟的数据，既能训练感知模型，也能检验机器人是否在正确部位抓住物体。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| PBR | Physically Based Rendering | 用反照率、粗糙度和金属度等描述材质 |
| VLA | Vision-Language-Action | 从图像、语言及本体状态预测动作 |
| CoACD | Collision-Aware Approximate Convex Decomposition | 为模拟碰撞几何做近似凸分解 |
| GLB | GL Transmission Format Binary | 论文描述的场景几何和材质文件格式 |

## 为什么重要

| 项 | 核对结果 |
| --- | --- |
| 机构 | 慕尼黑工业大学（Technical University of Munich）；场景由 Physicl 艺术家制作 |
| 场景 | 6,499 个：4,999 个住宅房间、1,300 个公共室内空间、200 个户外空间 |
| 资产与实例 | 约 115,000 个不同 3D 资产、1,600 类、567,506 个摆放实例（表 1） |
| 物理交互示范 | 30,084 个成功仿真示范，约 1,000 万帧、139.9 模拟小时；只覆盖 1,155 个场景和 2,052 个目标物体 |
| 许可证 | 未公开（截至 2026-11-29 官方项目页数据区为 Coming soon，未见研究数据与资产公开使用许可） |
| 重定向就绪度 | 暂未就绪（完整资产尚待发布；论文示范面向 Franka 平行夹爪与给定移动底盘，跨形态迁移须按目标机器人重新核对观测、动作定义与 GLB 米制坐标） |

同一资产的材质、几何和位姿可服务[视觉 3D 重建](../methods/visual-3d-reconstruction.md)，其碰撞形状和部件标注则服务[机器人操作](../tasks/manipulation.md)。箱体、外壳或花梗能不能被夹起，与它是不是任务想要的抓取部位，是两个不同的问题。

## 主要技术路线（核心机制）

1. 艺术家以现实物体为参考统一尺度、轴、枢轴和 PBR 规范，人工布置房间；自动验收结合视觉和建筑审核。模拟处理从场景提取资产及墙体等外壳，以 CoACD 生成碰撞近似，依部件材质密度推导质量和惯性，并从发光材质建立灯光。
2. 感知侧在可行走区采样相机，利用独立灯光控制得到日夜变体，并渲染反照率、粗糙度、金属度、法向和深度等监督。公开论文的图表不是原始训练样本下载。
3. 操作侧对 Franka 平行夹爪采样对跖抓取，经过力闭合、碰撞及仿真稳定性筛选；对抓错位置有意义的物体（论文给出约 29%），额外记录接触部件。放置候选按向上网格面和物体占地筛选；底盘路径用膨胀后的占据栅格规划，动作在 MuJoCo 中闭环执行，仅保留成功示范。

### 流程总览

```mermaid
flowchart TD
    ART["艺术家建模和布景"] --> REVIEW["自动技术验收与人工审核"]
    REVIEW --> SCENE["米制几何、部件语义、PBR 与发光材质"]
    SCENE --> RENDER["可控照明、相机采样、监督渲染"]
    RENDER --> VISION["内在分解、实例分割、三维重建"]
    SCENE --> SIM["场景图、碰撞凸包、质量和惯性"]
    SIM --> PLAN["抓取与放置候选、底盘路径"]
    PLAN --> DEMO["MuJoCo 闭环筛选专家示范"]
    DEMO --> POLICY["微调 VLA 并评测移动取放"]
    SCENE --> PART["部件可供性与接触标注"]
    PART --> POLICY
```

## 工程实践

- **开放核查（2026-11-29）：** [官方项目页](https://liu115.github.io/physicl-scenes/)可看场景、部件、灯光和模拟操作演示；数据区仍是 **Coming soon**。未见全量下载、训练代码、基准发行包或资产许可。源码运行时序图不适用；上图根据正文，不是已验证的代码调用链。
- **拿到数据后先做小验收：** 抽一间房核对 GLB 米制坐标和摆放层级，再对一个抓取对象分别检查可见几何、碰撞几何和质量/惯性是否匹配。导入另一模拟器不应假定物理参数和坐标能无损继承。
- **接入策略前：** 附录 E.4 的仿真示范以 20 Hz 记录腕部和底盘相机、约束下的关节目标和相对底盘目标。换机器人时重新核对观测、动作定义和场景划分，不把场景文件当成可直接微调的动作集。

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 实验与评测

| 评测项 | 作者报告 | 边界 |
| --- | --- | --- |
| 逆渲染（表 3） | 三个内在分解模型在 Infinigen Indoors 的粗糙度误差及 MAW 的反照率强度误差均取得表中最低值 | 各项指标并非全面领先 |
| 3D 实例分割（表 4） | Mask3D 中，ScanNet200 加 Physicl 后，对 ScanNet++ 的 AP 从 15.0 到 19.4、Replica 从 27.2 到 33.9 | 真实数据仍在训练中；不是只用合成场景 |
| 3D 重建（表 5） | 8 视图 GenRecon 在 ScanNet++ 的 Chamfer 距离为 8.85 cm，对照 3D-FRONT 是 9.96 cm | 只评估输入可见的 GT 区域 |
| 移动取放（表 6） | 留出 43 场景、222 个 episode；最佳 π0.5 完整成功率 15.2%，独立报告 Reach、Pick、Surface | 主表使用专家负责中间长距导航；作者的端到端长距设置为 0%，不能把主表写成全自主长程结果 |
| 扫描环境迁移（表 7） | 35 场景、183 个取物 episode；π0.5 使用 Physicl 训练达 13.8%，MolmoSpaces 为 5.6% | 在 SimNet++ 中对 ScanNet++ 扫描场景做 real-to-sim，仅抓取、不是真机 |
| 部件可供性（表 8） | 61 个有标签物体、292 个 episode；π0.5 加标签后成功率 17.8%→19.4%，成功抓取中的正确部件比例 56.6%→65.3% | 可供性准确率分母是成功抓取，不是全部尝试 |

## 结论

**Physicl Scenes 值得作为高保真感知监督和移动取放数据的候选，不能用视觉质量或仿真增益替代真机验证。**

1. 用资产数描述模型库，用实例数描述布置密度，用轨迹数描述动作监督，不混用。
2. 采纳部件级标签时分别报告任务成功与抓对部件；两指标回答不同问题。
3. 复核导航交接和短距离起点；真实扫描的仿真也要与实机独立报告。
4. 在下载入口和许可落地前，把它作为论文与公开演示参考，不列进可立即复现的数据资产。

## 与其他工作对比

- [HSSD-200](dataset-hssd.md) 同为高质量人工布置路线，更偏住宅和目标导航；论文表 1 按房间统计，不能和 HSSD 常见的住宅场景计数直接对比。
- [MolmoSpaces-CommonSense](paper-molmospaces-commonsense.md) 将抓取部位放在更广的操作常识评测中；Physicl 表 7 的训练数据对照是 **MolmoSpaces**，并不是与 CommonSense 的排行榜横比。
- [Spatial Foundry](paper-spatial-foundry.md) 也以可渲染 3D 场景供给视觉监督；Physicl 的区分点是人工布景、显式物理属性和闭环移动取放轨迹。

## 局限与风险

- 人工制作与审核比程序生成贵；刚体静态场景不表达流动人群或布料变形，基准也不覆盖开抽屉或清理桌面。
- 同一物体该抓哪个部位取决于意图，如拿杯喝水或收纳可能需要不同接触点；论文标注不随任务改变。
- 论文的视觉逼真度评分来自 VLM 评估，不等价于人工审查或物理保真度测量。

## 关联页面

- [视觉 3D 重建](../methods/visual-3d-reconstruction.md)
- [操作任务](../tasks/manipulation.md)
- [VLA 方法](../methods/vla.md)
- [具身数据纵深 Stage 4](../../roadmap/depth-embodied-data.md#stage-4-扩增与合成用便宜的数据换贵的数据)

## 参考来源

- [论文全文核对与索引](../../sources/papers/physicl_scenes_arxiv_2611_33137.md)
- [官方项目页与开放核查](../../sources/sites/physicl_scenes.md)

## 推荐继续阅读

- [官方视频：场景、部件和取放演示](https://youtu.be/UgyQFQSU-oc)
