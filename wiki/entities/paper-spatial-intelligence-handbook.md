---
type: entity
project_id: spatial-intelligence-handbook
title: "Spatial Intelligence: Foundations, Architectures, Methodologies, Applications and Challenges"
tags: [paper, survey, spatial-intelligence, perception, world-models, embodied-ai, robotics, oxford, nus, ntu, rochester, cuhk, umac, stanford, imperial, monash, cambridge, ucla, harvard, microsoft, unitn, mit, uiuc, columbia, uw-madison]
status: draft
updated: 2026-12-25
arxiv: "2612.31362"
project: https://spatial-agi.github.io/
summary: "39 位作者的 662 页空间智能 handbook；以持续更新的世界中心表征衔接感知、推理、预测、行动，从几何认知史、表示与模型深入到具身、孪生等应用及评测开放问题。当前仅核读重点章节，非单一已复现模型。"
related:
  - ../methods/robot-visual-perception.md
  - ../methods/visual-3d-reconstruction.md
  - ../methods/generative-world-models.md
  - ../concepts/embodied-perception-six-spatial-representations.md
  - ../concepts/embodied-semantic-cognitive-map.md
  - ../tasks/manipulation.md
sources:
  - ../../sources/papers/spatial-intelligence-handbook-arxiv-2612-31362.md
  - ../../sources/sites/spatial-intelligence-handbook.md
  - ../../sources/repos/awesome-spatial-intelligence.md
original:
  - ../../sources/papers/spatial-intelligence-handbook-arxiv-2612-31362.md
---

# Spatial Intelligence Handbook：空间智能的基础、架构、方法、应用与挑战

## 一句话定义

空间智能不仅是看懂或生成空间，还要求智能系统维护、更新并利用与物理世界相对应的内部状态，服务感知、推理、预测、行动和任务反馈的闭环。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| SLAM | Simultaneous Localization and Mapping | 在线定位与地图更新 |
| VLA | Vision-Language-Action | 从视觉、任务语言和本体到可执行动作 |
| JEPA | Joint-Embedding Predictive Architecture | 在表征空间预测而非必须生成像素 |
| TAMP | Task and Motion Planning | 结合离散任务与连续运动可行性 |
| 4D | Four-Dimensional | 三维空间与时间动态 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 作者 | Shengqiong Wu、Yu Zhao、Tianjie Ju、Jundong Xu、Bobo Li 等 39 位 |
| 机构 | 牛津大学、新加坡国立大学、南洋理工大学、罗切斯特大学、香港中文大学、澳门大学、斯坦福大学、帝国理工学院、蒙纳士大学、剑桥大学、加州大学洛杉矶分校、哈佛大学、微软研究院、特伦托大学、麻省理工学院、伊利诺伊大学厄巴纳-香槟分校、哥伦比亚大学、威斯康星大学麦迪逊分校、加州大学默塞德分校 |
| 原文 | [arXiv v1](https://arxiv.org/abs/2612.31362v1)，2026-12-18，662 页、163 图、78 表 |
| 官网 | [Read](https://spatial-agi.github.io/read/) · [Explore](https://spatial-agi.github.io/explore/) · [配套文献清单](https://github.com/spatial-agi/awesome-spatial-intelligence) |
| 核对范围 | 全文已经取得；实读 Preface、Ch1–7、§8.1–8.2/8.6、§9.1/9.5、§11.1、Ch15–17 及全书目录结构。因 662 页尚未读完，保持草稿。 |

## 为什么重要

同一机器人需求经常跨越感知、地图、语言、学习策略和经典控制。Handbook §2.2 提供统一的接口视角，而非把所有任务归于一种模型。工程上，重建纹理清晰与空间定位正确、空间问答正确与实际抓取成功、视频预测逼真与干预后动力学可靠，要分别验收。

## 核心原理：世界表征闭环

作者在 §2.2 定义环境到表征的映射，给出四类算子：感知从观察写入表征；推理在当前状态增添隐含关系和约束；预测以状态与假定动作向未来推进；行动从表征读出行为。式 (2.7) 还引入具体任务，式 (2.8) 以既往状态、动作和新观测修订共享状态。表示不限定点云、图、隐场或 latent；几何坐标、拓扑连通、语义和功能属性可互补，不应取消坐标系、尺度、时间与不确定性。

```mermaid
flowchart LR
  E["物理环境"] --> O["多模态观测"]
  O --> P["感知与对齐"]
  P --> Z["世界中心表征与置信状态"]
  Z --> R["推理：当前关系与约束"]
  Z --> F["预测：动作条件未来"]
  R --> A["任务条件决策与行动"]
  F --> A
  T["任务与代价"] --> A
  A --> E
  E --> N["反馈观测"]
  N --> U["状态管理与修订"]
  A --> U
  Z --> U
  U --> Z
```

以上为按作者概念重绘，不是新增运行代码或实验结果。推理和预测在式 (2.4)/(2.5) 作用不同；相同图像条件（框、深度、轨迹、mask）下生成画面，不能单独说明状态持久、尺度真实或控制有效。

## 全书目录导航

| 部分 | 章节与主题 |
|---|---|
| I Introduction | 1 学科动因与五个历史阶段（符号认知、几何概率、学习表示、基础模型、世界中心）；2 定义与正式框架；3 全书阅读路线 |
| II Representation | 4 单模态 2D/3D/4D、语言、音频及特定领域；5 跨模态 2D-text、3D-text、audio-text、vision-vision |
| III Perception to Generation | 6 空间感知（检测、分割、定位、地图、时空跟踪）；7 空间推理（规则、学习、基础模型、混合及 benchmark）；8 重建、生成和世界模型 |
| IV Applications | 9 具身系统；10 XR 等虚拟现实；11 地理空间系统与数字孪生；12 生物医疗与自然科学；13 智能辅助；14 建筑、体育、文化遗产、海洋、零售等 |
| V Futures | 15 可观测、充分、持久、真实预测、互动；16 研究与评测缺口、部署瓶颈与未来；17 总结 |

已核读 Preface、Part I–II、Ch6–7 和 Part V 的主要章节正文，Part III–IV 其余正文正在分节读。详细[分章阅读进度](../../sources/papers/spatial-intelligence-handbook-arxiv-2612-31362.md)列出余项。目录级导航不代表每章已经通读或表中每篇引用均为可靠独立结果。官网标称覆盖 3,031 文献、574 数据集与 benchmark、124 工具、104 里程碑；[策展目录固定版本](https://github.com/spatial-agi/awesome-spatial-intelligence/tree/c71e6e26bf7e1b0d8d4c6700785452384dd1f6b9) 的 README 解析所得是 1,466 条特定格式列表行，含跨章重复且表格条目另计，不能互换统计。

## 工程实践

### 从表示选型到世界模型（Ch4、Ch5、§8.6）

- 2D 图像网格中的 depth 与 normal 分别携带距离和方向，深度还须区分轴向与径向含义；点云不自带面连接，体素三维稠密内存随分辨率立方增长，Mesh/隐场/NeRF/3DGS在渲染、碰撞与拓扑处理方面不能互换。Table 4.1 的优缺点仅定性比较。随时间重建与具有点身份的追踪是两种不同要求。
- 跨模态先明确 global / region / relation 对齐粒度与目标。三维共享坐标、图像重投影、跨视角语言特征对齐只能在各自假设下提高一致性，不等于严格 SE(3) 等变与度量尺度都正确。
- §8.6 式 (8.71) 概括动作和观测条件的状态预测，书中把表示式、生成式、心理世界模型按预测对象划分；并单列代码生成规则、物理仿真执行的路径。表示预测、显式未来观测和其他主体信念/行动各自验证，不能只按输出视频或 latent 给模型能力做绝对排序。式 (8.72) 是带目标编码器的示意通式而非所有 JEPA 变体的真实配置。


针对 §9.1 的操作支点，可把一个机器人桌面任务拆成四个互补问题：从视角和对象变化中建立稳定 keypoint/对应关系；辨识能抓、能放、能施力等对象功能；给通用策略输入公制或物体坐标、显式空间中间量；在 TAMP 或优化中检查碰撞、关节、接触与任务顺序。作者列举 KALM、Robo-ABC、SpatialVLA、3D-VLA、ReKep 等作为各类代表，**不是声称将这些方法组合成一个可部署策略**。Table 9.1 归纳各支点下不同 benchmark 与指标，示意图的条形数据不作实测指标引用。

- 感知与估计：先校准 RGB-D、相机外参、尺度和时钟；视角改变、遮挡后保持对象身份，并可区分观测与估计。§5.5 将视角对齐置于跨语言对齐前，§15.1 提醒单张图像不足以唯一确定绝对尺度、质量或锁的状态。
- 执行：分别记录观测可靠性、规划可行性、第一阶段抓取、最终任务成功和失败恢复；不能只看静态空间问答。§7.3.2 的策略输入包括视觉、语言和本体，动作块表示由具体系统定义，不规定统一维数频率。
- 世界模型：固定初始状态，改变行动，比较预测与实际后果；对照视觉质量、几何一致、动力学和真实决策四层，必要时增触觉/力或主动多视点。§15.4 的干预检查不是已完成统一 benchmark。
- 系统时钟：采用任务所需的传感和控制快速回路，将慢大模型作为查询或重规划部件。§16.3 提出内环时延问题，但未规定通用控制频率。数字孪生 §11.1 要检查状态同化与同步延迟，而非只确认 3D 资产可渲染。

### 重建与空间生成的接口（§8.1–8.2）

- 图像生成核心的条件注入机制与输入模态独立；训练自由不等于单步推理。布局约束、mask、深度或 pose 只表示可控性；按对应约束衡量误差，不用像素质量合并为公制几何指标。编辑在目标区域满足指令、非目标区保持身份与多轮一致的要求应分别检验。
- 3D 资产生成区分原生学习、固定 2D prior 的 per-asset SDS 优化、多视图生成再重建、直接预测或 latent 生成。只有直接前向重建是单次网络输出，latent 生成仍可能多步采样。多视一致未必保证可用 Mesh：需检查拓扑、水密、材料与渲染光照分离以及碰撞。场景的视图一致也不等价于可导航。
- §8.2.3 区分传感重建与生成补全：可见区域应匹配观测，不可见区域的结果是推测；校准不足需单独确认尺度。少视角、多视角的计算成本与模型记忆有不同瓶颈，FlashAttention 降低显存而非消除二次计算量。不能把新视图 PSNR 当作深度、公制位姿或表面精度。
- 全景的 ERP 极区畸变与水平 wrap-around、cubemap 面边界分别验收；单点 360° 覆盖也仍有遮挡与尺度歧义。3D 编辑需保护未编辑部分、多视一致、形状与材料，而不只是改颜色；训练无更新仍可能进行场景迭代优化。

### 空间推理、代理与混合架构（Ch7）

- 规则方法能显式检查公制几何、物理与任务约束，但求解证书依赖输入、模型与假设；局部优化失败不说明无可行解。等变网络须检查采用的变换群与实际各层，数据增强不能保证精确等变。因果干预和普通统计条件化不能混用。
- 大模型推理链、生成代码、工具调用、记忆及动作并非互斥架构。代理的核心是根据反馈调度观测、查询、预测、执行与恢复；需记录工具参数坐标/单位、记忆的写入/删除和状态陈旧度。仅使用 VLA 或世界模型并不证明具备闭环代理。
- §7.3.8 使用已训练世界模型作为推理工具，分未来像素、结构化世界状态、动作条件轨迹、预测 latent 四类反馈；§8.6 则讲模型本身构建与学习。更多想象步骤并不必然提高准确率，应针对查询的证据缺口选择反馈形式，并检查预测真实性与推理代价。
- §7.4 混合架构的三种组合方式是固定流水线、验证反馈迭代与可微端到端；异构模块之间的尺度/参考系、开放词表与封闭谓词、时延、误差与难以定位失败来源都是核心限制。Table 7.5/7.6 是不同数据源与能力的覆盖表，不能把静态空间问答准确率推导为实时闭环任务成功；建议做部件替换消融、重规划/失败恢复与整任务时延评价。

### 感知与物流工程的验收要领（Ch6、§9.5、§11.1）

- 感知输出分层评估：检测/分割 mAP、关键点 OKS 与公制关节误差不同，6D 对称位姿需 ADD-S/BOP-AR；相对深度不能替代公制尺度。SLAM 同时评价轨迹和地图精度、覆盖、延迟；3DGS 画质不是几何与定位指标。跟踪区分检测与跨帧身份关联；时间定位区分完整离线视频与流式因果时序。语言/音频定位含零目标或不可辨识场景时允许拒答。
- 物流从单机抓取扩展到多机任务分配、定位、路径调度、吞吐与人机协同风险；不要以一个检测分数替代最终拣选成功率与周期，也不能从论文示意安全区直接推导合规。§9.5 未给出各仓库共享的实验结果。
- 数字孪生三环节是构建、物理行为模拟与状态同步反馈；仅扫描资产是数字模型，单向自动同步是 digital shadow，双向自动交换才符合该章所引 twin 分类。Table 11.1 无共享实时同步 benchmark，需为具体资产单独设计状态滞后、物理一致性与闭环验收。

### 依据 §15–16 设计评估

| 维度 | 可执行的验收问题（工程推导） |
|---|---|
| 可辨识与证据 | 证据不足允许拒答或请求额外测量；比较主动与被动观测、去图/乱序对照 |
| 状态充分性 | 锁定表示后测试新任务、变换坐标系与跨视角尺度，避免为单一指标过拟合 |
| 持久与修订 | 同一路径重访，遮挡后对象移位；检测旧记忆是否被纠正，而非重复存入 |
| 预测有效 | 控制起点、变化动作，测真实结果；校准置信和 OOD 外推边界 |
| 决策与安全 | 闭环成功率、恢复率、耗时及干预，必要时报告任务完成的分项分母 |
| 资源约束 | 以交互预算、设备能耗与状态滞后对照准确率，不以统一感知 fps 推导机器人控制频率 |

### 源码运行时序图

不适用：Handbook 是综述与文献策展，[仓库树](https://github.com/spatial-agi/awesome-spatial-intelligence/tree/c71e6e26bf7e1b0d8d4c6700785452384dd1f6b9) 以 README、章节文献和图片为主，未发现该综述自己的训练、推理、部署路径或权重，也未见独立 LICENSE；各引用软件应单独核验。

## 结论

Handbook 的实际价值是把分散的空间研究归入可检验的世界状态循环，而不是单独提供新策略。

- 从 §2.2 掌握表征与四类操作，再按任务选读 Ch6–9；不要因一个方法涉及空间条件就将它称为闭环空间智能。
- 先核对态势重访和语义/公制一致性，再检查推理、动态预测和动作成功，要求各模块沿同一状态更新。
- 由任务需求设计表示而不是单纯最大化重建质量；接触、动力学与人类反馈有时必须在实机测量。
- Ch16 提议将持续状态与渲染分开、按查询选择工具、学习状态写入策略及共享状态版本管理；这些是可证伪方向，未宣称已实证通用方案。

## 局限与风险

- 662 页全书其他正文未逐段核读，不能声明全书通读。草稿不是作者资源不存在。
- 综述归纳异构基准、不同平台与指标，不是统一训练预算下排序；不把引文中作者报告当独立复现。
- 文献清单不是可运行基础模型。资源代码、数据、权重需分别查许可证与版本。
- 正确的地图不必然是可交互的世界状态；反馈滞后、动态遮挡、未知材质、传感噪声和动力学缺失都会限制安全部署。

## 关联页面

- [机器人视觉感知](../methods/robot-visual-perception.md) · [视觉三维重建](../methods/visual-3d-reconstruction.md) · [具身感知六种空间表示](../concepts/embodied-perception-six-spatial-representations.md)
- [语义认知地图](../concepts/embodied-semantic-cognitive-map.md) · [生成式世界模型](../methods/generative-world-models.md) · [机器人操作](../tasks/manipulation.md)
- [WAM 纵深](../../roadmap/depth-wam.md)

## 参考来源

- [ArXiv 原文选读核验记录](../../sources/papers/spatial-intelligence-handbook-arxiv-2612-31362.md)
- [官网导航](../../sources/sites/spatial-intelligence-handbook.md)
- [固定配套文献清单](../../sources/repos/awesome-spatial-intelligence.md)

## 推荐继续阅读

- [完整原文](https://arxiv.org/html/2612.31362v1)
- [按章节阅读](https://spatial-agi.github.io/read/)
- [文献与数据集探索器](https://spatial-agi.github.io/explore/)
