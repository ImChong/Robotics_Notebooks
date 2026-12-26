---
type: entity
project_id: artificial-body-part-sensory-representation
title: "Developing a sensory representation of an artificial body part"
doi: "10.1038/s41467-026-79436-2"
venue: "Nature Communications 2026"
tags: [paper, neuroscience, tactile, wearable-robotics, human-robot-interaction, cambridge, ucl, epfl]
status: complete
updated: 2026-12-25
summary: "健康成人佩戴足趾操控的第三拇指，通过装置与手掌自然接触传递间接触觉；初次使用即可分辨刺激，7天训练后S1的D6与生物手指表征更相似，但不证明新皮层区域、完整具身所有权或长期因果变化。"
related:
  - ../concepts/tactile-sensing.md
  - ../concepts/embodiment.md
  - ../tasks/teleoperation.md
  - ../tasks/manipulation.md
  - ./paper-body-schema-policy.md
sources:
  - ../../sources/papers/developing-sensory-representation-artificial-body-part.md
original:
  - ../../sources/papers/developing-sensory-representation-artificial-body-part.md
---

# Developing a sensory representation of an artificial body part / 人工身体部件的感觉表征如何形成

## 一句话定义

佩戴第三拇指时，装置对皮肤自然产生的力和振动足以向人体提供有意义的感觉信息，短期训练可改变其与原生手指的神经表征关系。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| D6 | Digit 6 | Third Thumb 人工第六指，并非生物第六指 |
| S1 | Primary Somatosensory Cortex | 初级躯体感觉皮层 |
| fMRI | Functional Magnetic Resonance Imaging | 功能磁共振成像 |
| RSA | Representational Similarity Analysis | 比较不同刺激的活动模式 |
| TOJ | Temporal Order Judgement | 两刺激先后顺序判断 |
| JND | Just Noticeable Difference | 刚可辨差，越小表示阈值越低 |
| BCI | Brain-Computer Interface | 脑机接口；本文未直接验证BCI |

## 核心信息

| 项目 | 内容 |
|---|---|
| 作者 | Lucy Dowdall、Maria Molina-Sanchez、Giulia Dominijanni、Edmund da Silva、Viktorija Pavalkyte、Ema Jugovic、Matteo Bianchi、Fumiya Iida、Dani Clode、Tamar R. Makin |
| 机构 | 剑桥大学、伦敦大学学院、洛桑联邦理工学院、比萨大学、Dani Clode Design |
| 正式论文 | [Nature Communications 17, 12353](https://doi.org/10.1038/s41467-026-79436-2)，2026-12-21 |
| 原文与公开材料 | [PMC全文及补充材料](https://pmc.ncbi.nlm.nih.gov/articles/PMC13895299/)；[OSF](https://osf.io/c76xd/)；[Source Data](https://pmc-oa-opendata.s3.amazonaws.com/PMC13895299.1/41467_2026_79436_MOESM4_ESM.xlsx) |

## 为什么重要

人体使用可穿戴机器人时，感知闭环不必完全由电子传感器、人工触觉映射与刺激器重造；现有机械耦合可能已经给用户信息。对于灵巧手遥操作、辅助设备与外骨骼的人机交互，应测量人是否能解释自然反馈，再决定额外反馈传感、映射和执行方式。它研究的是人体神经系统适应，不是机器人学习模型已具备人的脑表征。

## 核心原理与实验流程

1. 3D 打印 Third Thumb 安装于右手尺侧，两个大脚趾下压力传感器比例控制 2 DoF：左趾内收/外展、右趾屈曲/伸展。D6 接触物体时，机械结构、绑带和手掌自然传递振动和皮肤拉伸；D6自身没有感觉受体或主动反馈映射。
2. 材料变形、粗糙度双选任务使用户闭眼、戴白噪声耳机并从佩戴结构获得间接触觉；变形任务装置受实验者触发而非参与者操控；纹理任务断电被动，实验者操作轨道。TOJ 以外加振动器刺激 D1/D2/D5/D6（15ms、235Hz），检验先后顺序；这不是产品自带反馈电机。
3. fMRI 以 3T、2mm各向同性、TR1.5s 采集；在 S1（近 BA3b）对五生物指、D6、掌分别刺激。掌条件的振动器置于佩戴结构下，刻意模拟传播。以独立20人确定 ROI，GLM、预白化、跨 run 计算 Mahalanobis (crossnobis) 距离；两模式无差别的期望距离为0，不同并不直接表示脑区新生。
4. 实验组30人佩戴 D6 训练7天（约2h/天），对照20人单右手键盘及脚踏板，控制技能学习、手足协调和手指协同变化，但并不复现设备佩戴或其具体反馈与主体感。前后以 fMRI、行为、三摄像机手部三维运动重建和问卷比较。

```mermaid
flowchart TD
 A["足趾压力控制"] --> B["第三拇指两自由度"]
 B --> C["接触、绑带及皮肤自然耦合"]
 C --> D["人体原有感觉通路"]
 D --> E["感知任务与动作协同"]
 C --> F["S1刺激模式与fMRI"]
 F --> G["跨run RSA 距离"]
 E --> H["7天设备技能训练"]
 H --> E
 H --> G
 H --> I["具身问卷与运动学比较"]
```

## 实验与对照组比较

| 项目 | 观察与条件 |
|---|---|
| 总样本 | 102健康成人，其中材料任务22（纹理有效20）、训练组30/对照20、独立ROI 20、生物拇指对照10；各指标排除不同，不能把102当成所有检验样本量 |
| 材料辨别 | 变形和粗糙度心理测量斜率均显著大于0，p<.001；生物拇指对照更灵敏（p≤.017），不可称等于自然触觉 |
| TOJ | D6各指对和生物 D5&D1 JND 类似（p≥.661，BF10≤.194）；7天后未进一步改善，可能有天花板效应 |
| 初次 fMRI | D6 与掌在 S1 模式存在差异（n=48，p<.001，r(rb)=.952）；D6活动峰近 D3，利用原有手区而非独立新增第六指皮层 |
| 7天神经表征 | D6与生物指距离在D6组相对对照下降，F(1,396)=8.08，p=.005；掌距离交互 p=.675；两组生物指间距离均下降，键盘组下降更多 |
| 主观体验 | 躯体感觉评分训练后显著正向，t(28)=3.884，p<.001，d=.72；身体所有权及身体意象仍中性。主体控制感在训练前已正向 |
| 相关性 | D6-D1距离变化与感觉体验变化 r=-.441（n=29），p=.017；键盘 r=-.260（n=16），p=.331；两组相关系数差异不显著（p=.54） |

## 工程实践

- 人机触觉设计先区分自然机械传递、主动触觉反馈、运动控制输入三条通路；分别记录可解释性、时延、误判、长期舒适性和任务成绩。相同刺激能感辨，不等于闭环触觉控制已可用于任何任务。
- 对照设计须拆分新硬件、训练量、人体已有协同及反馈类型。可沿论文逐人配对，比较同个体前后变化，而不是把每个刺激、每个fMRI voxel当独立样本。
- 实际读取正式来源公开 workbook（15个 sheet），对 Fig6 使用两会话均有完整数据的个人配对，复算两组 Pearson r=-0.4410208394、-0.2600160606，与作者结果一致。未重新训练或复跑影像分析。
- **源码运行时序图：不适用。** 作者在论文称自定义代码与数据发布至 OSF，但实际匿名 API 清单仅看到共享 protocol、问卷、另一学习泛化研究的CSV；未见本篇完全可运行分析代码和原始 MRI，不能用论文声明代替实际可得验证。已核实来源数据表公开下载。硬件工程与代码许可仍需核对。

## 结论

附加机械结构自然传递的间接感觉信号，可支持新手的感觉辨别并在训练后与生物手表征更相似，但神经上的相似性不能代替完整可用性验证。

- 设计可穿戴机器人时优先确认接触是否自然提供有用信息，再添加主动反馈。
- 以材质辨别、时序判断、协调、主观体验分别验证，不用单项指标替代成功率。
- 保留明确对照和配对记录；不把相关性当做反馈方式的独立因果效应。

## 局限与风险

只涉及健康成人、单实验地点、七天训练与特定佩戴设备，不是临床假肢患者、脑机接口疗效或机器人策略训练。控制组不能隔离间接反馈的独立作用；未知表征是否长期保留、是否利用部分原有掌区资源、是否为任务成功所必需。论文 3T 空间分辨率及3mm平滑使 ROI 不精确等于 BA3b；不能夸大为新神经器官或脑区。公开 workbook 的相关复算也不能证明所有结果独立复现。

## 关联页面

- [触觉感知](../concepts/tactile-sensing.md) · [机器人本体](../concepts/embodiment.md)（本体接口与人体心理具身不是同一概念）
- [远程操作](../tasks/teleoperation.md) · [机器人操作](../tasks/manipulation.md) · [身体图式策略](paper-body-schema-policy.md)
- [接触操作纵深学习路线](../../roadmap/depth-contact-manipulation.md)

## 参考来源

- [正式论文、补充与来源数据核读](../../sources/papers/developing-sensory-representation-artificial-body-part.md)

## 推荐继续阅读

- [论文](https://doi.org/10.1038/s41467-026-79436-2)
- [剑桥大学官方说明](https://www.cam.ac.uk/research/news/brain-adapts-to-robotic-third-thumb-almost-instantly-study-finds)
