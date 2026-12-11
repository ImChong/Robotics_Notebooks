---
type: entity
tags: [paper, curated-index, awesome-egocentric-vision, sun254667-ego]
status: complete
updated: 2026-12-12
venue: "ICLR 2026"
project_id: touch-freeform-hoi
arxiv: "2510.14874"
project: https://guangyid.github.io/hoi123touch/
code: https://github.com/guangyid/TOUCH_release
summary: "TOUCH 以物体几何和细粒度文字为条件生成非固定抓握的静态三维手物姿态；公开仓库提供 WildO2 可视化，不等于发布生成器训练代码。"
related:
  - ../entities/awesome-egocentric-vision.md
  - ../overview/sun-awesome-ego-technology-map.md
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
  - ../tasks/teleoperation.md
original:
  - ../../sources/papers/sun_awesome_ego_noarxiv_027_touch-text-guided-controllable-generatio.md
sources:
  - ../../sources/papers/sun_awesome_ego_noarxiv_027_touch-text-guided-controllable-generatio.md
  - ../../sources/papers/sun_awesome_ego_catalog.md
  - ../../sources/repos/awesome-egocentric-vision.md
---

# TOUCH / 文字引导的自由形式手物交互生成

**TOUCH: Text-Guided Controllable Generation of Free-Form Hand-Object Interactions**，Guangyi Han、Wei Zhai、Yuhang Yang、Yang Cao、Zheng-Jun Zha，中国科学技术大学；ICLR 2026。对应 Awesome Egocentric Vision 编号 027/249。

## 一句话定义

给定细粒度接触文字和物体几何，生成一帧三维手姿态，例如用特定指腹推、戳或抬物体，并不只产生抓握。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| HOI | Hand–Object Interaction | 手与物体交互 |
| O2HOI | Object-only to Hand–Object Interaction | 仅物体帧与发生手物交互的帧配对 |
| DSC | Descriptive Synthetic Caption | 对交互意图和接触细节的合成文字描述 |
| TTA | Test-Time Adaptation | 测试时直接优化已生成的姿态 |
| P-IoU | Part Intersection over Union | 部位级接触区域交并比 |

## 为什么重要

「拿起」不是足够精细的条件。操作可能要求按住某处、从边缘抬起或推而不抓；显式比较哪部分接触，比只判断生成的手与物体没有穿透更有用。

## 核心机制

- **WildO2：** 在网络视频找一对交互前后帧，借手未遮挡的物体帧恢复几何并对到交互帧，再做相机、接触与形状修正，配上可描述指部位与物体位置的文字。不是从实物上直接采集触觉力值。
- **TOUCH：** 文字和物体几何先预测手与物体表面接触图；分层条件扩散将全局意图和局部接触细节融合成粗手姿，再通过学习式 refiner 与测试时优化减小接触错位和穿透。
- **输出边界：** 论文主要是几何姿态生成。没有同时生成电机指令、稳定接触力或连续动作时序；适合当做姿态先验或检查结果，不是零样本机器人操作策略。

```mermaid
flowchart LR
    V["网络视频帧对"] --> D["手物三维重建、接触对齐与描述"]
    D --> W["WildO2"]
    A["物体几何与交互描述"] --> C["预测手物接触图"]
    C --> P["粗到细条件扩散生成手姿"]
    P --> R["精修与测试时优化"]
    R --> O["单帧三维手物姿态"]
```

## 评测与对比

- 会议 PDF 摘要称约 **4.4k** 个交互、**92** 种意图及 **610** 个物体类别；同份 PDF 附录表 8 的 WildO2 行列出 **403** 个物体类别、约 **4.4k** 个物体实例/片段、**92** 种动作类别。两处类别数不一致，保留各自口径，未找到足以推导其等价的定义。
- 表 1：对改为单帧并加入优化后处理的 Text2HOI，TOUCH 的接触 P-IoU **0.776 vs 0.711**、P-F1 **0.844 vs 0.795**。这是论文测试集的姿势生成结果，不能当作真机任务成功率。
- 表 2：关闭 TTA 时，去掉 refiner 虽降低穿透深度指标（**0.723 vs 1.093**），也让接触 P-IoU **0.728 → 0.513**。手离物体更远可以降低穿透指标，不代表接触更准确。

## 工程实践

[公开代码固定版本 c4d54f4](https://github.com/guangyid/TOUCH_release/tree/c4d54f4445c56cc652e58cbd5215eb94b749c09b) 的入口是 WildO2 渲染。需要另取 WildO2 与 MANO，并遵守各自条款；MIT 是可视化仓库的许可证，不是外部资产许可。当前快照未见 TOUCH 训练、扩散推断或模型权重，不能由其复现表 1。本次只读源码，不跑渲染。

### 源码运行时序图

```mermaid
sequenceDiagram
    participant U as vis_render.py main
    participant D as WildO2 数组和模型
    participant R as render_single_data
    participant O as colored_mesh
    U->>D: 加载帧名称、手部参数、相机和物体网格入口
    U->>U: 校验帧名、初始化 MANO
    U->>R: 逐帧传入物体、手部位置和相机参数
    R->>O: 保存渲染 PNG
    R-->>U: 返回手物网格
    U->>O: 合并并输出 OBJ
```

## 局限与风险

附录 A.1.3 给出抓握偏置、掌面朝向错误、接触错位和穿透等失败例。几何优化并不能担保力闭合、动态可行或机器人可执行；几何来自重建也不是物体真值扫描。

## 结论

TOUCH 的增量是把文字指定的细粒度接触带入自由形式姿态生成。选用 WildO2 时要区分数据来源、姿态级指标和公开的渲染能力。

## 关联页面

- [操作任务](../tasks/manipulation.md) · [遥操作](../tasks/teleoperation.md) · [模仿学习](../methods/imitation-learning.md) · [视觉语言动作模型](../methods/vla.md)
- [Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md)

## 参考来源

- [会议原文与固定源码核对](../../sources/papers/sun_awesome_ego_noarxiv_027_touch-text-guided-controllable-generatio.md)
- [作者项目](https://guangyid.github.io/hoi123touch/)

## 推荐继续阅读

- 对照论文图 2 的数据制作和图 4 的姿态生成，再读表 2 消融与附录表 8 的统计口径。
