---
type: entity
project_id: touchorpose
arxiv: "2612.44071"
project: https://reaganwu.github.io/TouchOrPose/
code: https://github.com/ReaganWu/TouchOrPose
status: complete
updated: 2026-12-31
tags: [paper, monash, hkust, pku, seu, scut, siat, tactile-sensing, tactile, manipulation, benchmark, evaluation]
summary: "在手姿相近但实测压力相异的帧对上比较视觉模型、纯姿态基线与去图像重训；独立动捕揭示估计姿态混杂，评测力排序不等于绝对力校准。"
original: ../../sources/papers/touchorpose-arxiv-2612-44071.md
sources:
  - ../../sources/papers/touchorpose-arxiv-2612-44071.md
  - ../../sources/repos/touchorpose.md
  - ../../sources/sites/touchorpose-project.md
related:
  - ../methods/ai-benchmark-evaluation.md
  - ../methods/robot-sensor-integration.md
  - ../concepts/tactile-sensing.md
  - ../concepts/visuo-tactile-fusion.md
  - ./paper-sa-2605-13083-touchanything-a-dataset-and-framework-for-bimanu.md
  - ./paper-touch-aoe.md
  - ./paper-touch-jepa.md
---

# TouchOrPose：视觉触觉预测读到压力，还是只读到手姿？

## 一句话定义

不是新的图像力觉模型，而是借助同一手轨内姿态近似、压力不同的帧对，对视觉预测相较纯姿态基线的增益进行审计，并通过独立动捕手姿检验潜在混杂。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| V-IoU | Volumetric Intersection over Union | 压力图逐格最小值总和/最大值总和 |
| CoP | Center of Pressure | 压力中心 |
| CI | Confidence Interval | 对 episode 重采样的置信区间 |
| MoCap | Motion Capture | 独立于视频估计的手姿测量 |
| MANO | Model with Articulated Hand and Shape | 参数化手部网格 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 论文 | TouchOrPose: Auditing Whether Vision-to-Touch Models See Force or Only Hand Pose，arXiv:2612.44071v1（2026-12-28） |
| 作者 | Zhuoyu Wu（通讯作者）、Wenhui Ou、Yixing Zhang、Dongjun Wu、Xuhong Qiu、Jiachi Zhang、Pei-Sze Tan、Mingze Sun、Yu Sen To、Wenqi Fang、Dong Liu、Chuan Qin、Heshan Li |
| 机构 | 莫纳什大学（Monash University）、香港科技大学（HKUST）、北京大学（PKU）、东南大学（SEU）、华南理工大学（SCUT）、日本国立信息学研究所（NII）、中国科学院深圳先进技术研究院（SIAT）、Infyness.ai |
| 开放边界 | MIT 的 NumPy 审计包、固定匹配帧对、三种子姿态基线预测和部分结果已发布；完整训练、mask、协议和其他模型全测试预测待发布 |

## 为什么重要

在夹杯子、轻握与重握等同姿态不同载荷场景中，视觉模型可能仅利用手指弯曲、接触物体类别等捷径。普通重叠指标能奖励固定压力图，对控制最关心的载荷变化未必敏感。审计需区分几何可见性、力测量与实际操作策略的闭环有效性。

## 核心原理与流程总览

```mermaid
flowchart LR
 A["同步视频、21关节、217压力格"] --> B["掌坐标归一化，去全局位姿和手尺度"]
 B --> C["同手轨：最大关节差小于0.15掌长，压力差至少3"]
 A --> C
 C --> D["预测总压力方向排序，平局计0.5"]
 E["纯姿态基线、去图像重训"] --> D
 D --> F["episode 等权，三种子，4,000次bootstrap"]
 G["独立动捕手姿、50近邻查找"] --> H["重新匹配及基线"]
 H --> F
 F --> I["报告配对增益与区间，不当作绝对力或闭环成功率"]
```

同一 episode 同一手轨，30fps 视频每 10 帧读出（3Hz），用腕至中指根长度归一化、掌坐标下 21 关节最大位移小于 0.15；压力总和差至少 3 个数据集单位（217 个归一化格求和，非 N）。每个 episode 双手帧对合并，至少 30 对纳入均值，模型三次种子平均，episode 等权 bootstrap 4,000 次；差值先按同 episode 做配对。无需模型接收手姿或使用相同输出量纲。第二个网格匹配阈值 16.6mm 与关节来源同为 WiLoR，不能独立排除误差；真正独立的动捕姿态另行匹配与查表。

## 源码运行时序图

```mermaid
sequenceDiagram
 autonumber
 participant U as 用户预测或Track
 participant E as egotouch.py
 participant C as core.py
 participant D as CSV和NPZ数据
 U->>E: egotouch.score(pred, no_images)
 E->>D: pairs() 和 pose_only()
 D-->>E: 帧对、方向和基线总压力
 E->>E: accuracy() 校验索引、有限值和每episode对数
 E->>C: bootstrap() 和 paired_difference()
 C-->>U: accuracy、excess_over_pose、可选image_gain
 U->>C: audit(tracks, model, pose_only)
 C->>C: match_pairs()、episode accuracy 和配对差
 C-->>U: 自有数据审计结果
```

固定 EgoTouch 帧对入口不需要预测模型输出关节，只提供每个 hand track 的每 10 帧总压力；自有数据路径提供关节、实测压力及各模型分数。源码提供评分而非端到端训练或控制器；CoP helper 与论文的低预测总压处理条件需调用方核对。

## 实验评测与对比

EgoTouch 原拆分 2,228 episodes，取得并处理 1,844：训练 1,422、验证 172、测试 250；99,374 匹配对，128 episodes 至少 30 对（63任务），未见物体 78/147 可用、评分样本 46 episodes。下表均为作者实验，基线行另作本次 CPU 独立重算。

| 模型 | 力排序准确率（95% CI） | V-IoU | 去图像重训 |
|---|---:|---:|---:|
| 一张训练均值图/每手（比例1.55） | — | 0.277 | — |
| 纯掌姿态 | 0.552 [0.539,0.565] | 0.289 | — |
| 单帧视觉 | 0.616 [0.603,0.630] | 0.327 | — |
| HOPE | 0.701 [0.685,0.717] | 0.343 | 0.620 |
| TouchAnything | 0.747 [0.731,0.762] | 0.423 | 0.579 |

固定地图已有最佳重叠分数的 65.5%（约66%）。相对估计手姿的增益是 0.149/0.195（HOPE/TouchAnything），去图像重训增益 0.082 [0.066,0.097]/0.168 [0.153,0.184]。HOPE 的去图像版仍有 10 帧 3Hz、约3.3秒时序手姿；TouchAnything 的去图像版只见当前帧手姿，因此不能把两增益比值直接解释成模型视觉能力倍数。

**独立姿态揭示混杂。** 190/250 测试 episodes 有有效动捕关节。对其中仍由估计姿态匹配的 10,713 帧对（77 episodes），真正动捕差中位 0.40 掌长；无需图像的 50 近邻动捕查表 0.726 [0.698,0.752]，显著好于 HOPE 0.691，与 TouchAnything 0.741 差异 CI 包含 0。改用动捕匹配 22,883 对（73 episodes），去图像增益 0.070 [0.040,0.100]/0.118 [0.084,0.151]；对动捕查表的增益为 0.050 [-0.001,0.105]/0.066 [0.017,0.116]。两种姿态都匹配仅 25 episodes 时，两模型超越动捕查表的区间均含零；动捕最严 0.038 掌长仅16 episodes，HOPE 的像素增益 0.071 [-0.014,0.161] 不确定，TouchAnything 0.142 [0.077,0.211]。

**补充对照。** 双手/前臂遮挡相比等面积周边遮挡减分更多，但大面积遮挡造成分布外输入，两种局部手面 mask 重叠而撤回比较。冻结其他帧图像减分 0.055/0.067；CoP 方向准确率纯姿态 0.496、HOPE 0.632、TouchAnything 0.705（48,372 对，未做独立动捕方向检验）。EgoTactile 另仅验证单帧模型，四名戴手套测试者平均超纯姿态 0.120 [0.094,0.147]；64% 帧对用检测失败的备用框，裸手标签来自另一戴手套的手，不是独立裸手真值。检测漏帧虽不进入配对审计，却会影响部署（EgoTouch 11.7%测试帧漏检；HOPE 多输出空图）。

## 工程实践

- 固定提交 cb75cda，`egotouch_pairs.csv.gz`、`egotouch_pose_only.npz`、结果 JSON 均存在。无 GPU 的实测：原始 6 项测试函数均通过，固定基线重算 99,374 帧对 / 128 episodes / 0.552043 [0.539256,0.564631]；合成 quickstart 118,533 对 / 40 episodes，与作者示例一致。
- 新模型先报告恒定图底线，再报告同一数据集纯手姿和自己的去图像重训、配对差、episode 或任务层 CI，最后用独立测量的姿态复查。压力量纲、时间采样、漏检回合及缺失数据单列。
- 项目页 HTTP 200，配置与论文一致；[Hugging Face 静态演示](https://huggingface.co/spaces/ReaganWZY/TouchOrPose-demo) 可访问，六段记录的可视化不是新的模型权重或推理服务。MIT 仅覆盖自身代码：HOPE/EgoTactile 为 CC BY-NC 4.0，MoGe-2 权重为 CC BY-NC-SA 4.0，MANO/DINOv3 自有许可，EgoTouch 数据集许可证在作者核查时未标明。

## 局限与风险

预先规定的有效性检验要求纯姿态准确率 CI 下界至多0.52，实际0.539，因此确认性分析作废，全报告按探索性结果阅读；19个匹配定义重叠、无多重比较校正。阈值变严会减少独立 episode，动捕也有误差，未以动捕关节重新训练新基线。HOPE 从外部检查点微调、TouchAnything 单相机重训12 epochs（原论文25），非官方完整训练。只证实有超估计姿态的排序信息，部分来自更精细手形、手套/物体形变或运动；不校准真实牛顿、完整压力场或裸手跨域，不提供真机闭环成功率。训练全流程126次约2TB只是作者估算，本次未重训或重跑视觉模型。

## 结论

TouchOrPose 的主要价值是给视觉力觉伪标签补充可审计的对照，而不是给预测力一个传感器资格。

- 普通 V-IoU 必须一起报告恒定底线，别把重叠得分当作识别载荷变化的能力。
- 报告相同帧对的配对增益与独立 episode/任务样本数，而非将99,374帧对当成独立观测。
- 估计姿态匹配仍可能遗漏真实姿态差；独立动捕或其他测量是关键控制。
- 排序正确也不代表压力幅度、位置和控制带宽正确；接触任务最终须真实力测量及闭环验收。
- 仅复算已发布姿态基线和评分工具，不等于复现作者的训练与所有消融。

## 关联页面

- [AI 模型与智能体基准评测](../methods/ai-benchmark-evaluation.md)：预先登记检验及配对统计。
- 将配对力排序作为感知证据，与操作任务成功率分别验收。[具身评测基准选型闭环](../overview/hub-embodied-eval-benchmark.md)
- [机器人传感器集成](../methods/robot-sensor-integration.md)：独立测量、同步与误差预算。
- [触觉感知](../concepts/tactile-sensing.md)与[视触融合](../concepts/visuo-tactile-fusion.md)：区分实际传感和视觉补全。
- [TouchAnything / EgoTouch](./paper-sa-2605-13083-touchanything-a-dataset-and-framework-for-bimanu.md)：被审计的模型与数据。
- [Touch-AoE](./paper-touch-aoe.md)、[Touch-JEPA](./paper-touch-jepa.md)：联合表征的增益仍需纯姿态、留出与独立测量对照。
- [接触丰富操作纵深](../../roadmap/depth-contact-manipulation.md)：Stage 3 先验收观测再训练控制策略。

## 参考来源

- [论文全文与附录核查](../../sources/papers/touchorpose-arxiv-2612-44071.md)
- [公开代码与数据审计](../../sources/repos/touchorpose.md)
- [官方项目页和演示](../../sources/sites/touchorpose-project.md)

## 推荐继续阅读

- [论文 PDF](https://arxiv.org/pdf/2612.44071v1)、[GitHub 固定源码](https://github.com/ReaganWu/TouchOrPose/tree/cb75cda82e943f8ec3465190e496a79283d7c2a0) 与 [EgoTouch 原始数据](https://huggingface.co/datasets/zhouzhoujy/EgoTouch)。
