# Disney Research Los Angeles — Research 总览

- **核对范围：** 已核查并读取官方/一手页面全文（https://la.disneyresearch.com/research/，HTTP 200 可读文本 1988 字符）。
- **通读：** 已完成

> 来源归档（ingest · 机构研究门户）

- **标题：** Research - Disney Research
- **类型：** site（机构研究总览）
- **机构：** Disney Research（Los Angeles）
- **官方入口：** <https://la.disneyresearch.com/research/>
- **出版物目录：** <https://la.disneyresearch.com/publication/>
- **入库日期：** 2026-08-01
- **一句话说明：** Disney Research LA 的研究门户：声明兼顾基础与应用研究，三大方向为 Robotics、AI & Machine Learning、Immersive Technologies；近期出版物以角色机器人 / 运动重定向 / 接触估计为主。

## 为什么值得保留

- 本站是仓库内多条 Disney 资料（Olaf、BDX、VMP、ReActor、Holotile、Newton 发起方叙事等）的 **官方 LA 入口**，需要一页枢纽把「机构页 → 已升格 wiki」串起来，避免只散落在单篇论文归档里。
- 门户强调与大学共址（文案写 **California Institute for Technology / Caltech**、Internship、Academic Consultants），便于读者理解产业实验室与学术合作形态。

## 开源状态（门户级，2026-08-01 核查）

| 项 | 结论 |
|----|------|
| 研究门户本身 | 导航 + 方向介绍 + Recent Publications 卡片；无统一「开源组织」索引 |
| 出版物页 | 多数条目提供 PDF / Additional Content 下载（以各论文页为准）；**不**等于训练/部署代码开源 |
| Holotile | 见 [disney-research-la-holotile.md](disney-research-la-holotile.md) — **确认未开源** |
| 角色机器人线 | Olaf / BDX 等以 PDF 与演示为主；社区对照实现见 Open Duck 系列 wiki，勿与官方仓混淆 |
| YouTube | [DisneyResearchHub](https://www.youtube.com/user/DisneyResearchHub) |

## 研究方向（门户归纳）

| 方向 | 门户表述要点 | 本库主要落点 |
|------|--------------|--------------|
| **Robotics** | 角色机器人、运动控制、接触丰富场景等 | [Olaf](../../wiki/methods/disney-olaf-character-robot.md)、[ReActor](../../wiki/methods/reactor-physics-aware-motion-retargeting.md)、[VMP](../../wiki/entities/paper-notebook-vmp.md)、[BDX 索引](../../wiki/entities/paper-notebook-design-and-control-of-a-bipedal-robotic-characte.md)、[Open Duck Mini](../../wiki/entities/open-duck-mini.md) |
| **Artificial Intelligence & Machine Learning** | 与机器人/动画方法交叉的学习方法 | 同上运动学习簇 + 出版物中的 Transformer / diffusion 等条目 |
| **Immersive Technologies** | 沉浸式体验相关硬件与交互 | [Holotile](../../wiki/entities/disney-holotile.md) |

## Recent Publications（门户首页卡片，2026-08-01 抓取）

门户「Recent Publications」列出（标题以站点为准；细节以各 publication 页为准）：

1. [Olaf: Bringing an Animated Character to Life in the Physical World](https://la.disneyresearch.com/publication/olaf-bringing-an-animated-character-to-life-in-the-physical-world/) — PDF: [Olaf-Website-1.pdf](https://la.disneyresearch.com/wp-content/uploads/Olaf-Website-1.pdf)
2. [CoCo-InEKF: State Estimation with Learned Contact Covariances in Dynamic, Contact-Rich Scenarios](https://la.disneyresearch.com/publication/coco-inekf-state-estimation-with-learned-contact-covariances-in-dynamic-contact-rich-scenarios/)
3. [ReActor: Reinforcement Learning for Physics-Aware Motion Retargeting](https://la.disneyresearch.com/publication/reactor-reinforcement-learning-for-physics-aware-motion-retargeting/)
4. [Autonomous Human-Robot Interaction via Operator Imitation](https://la.disneyresearch.com/publication/autonomous-human-robot-interaction-via-operator-imitation/)

出版物筛选栏可见 Robotics / Visual Computing 等大批量历史条目；完整列表见 [Publications Archive](https://la.disneyresearch.com/publication/)。

## 协作与招聘入口（门户文案）

- **Caltech 共址**（文案拼写为 California Institute for Technology, Pasadena, CA）
- **Internship Program**
- **Academic Consultants**

## 对 wiki 的映射

1. **[Disney Research LA（实体页）](../../wiki/entities/disney-research-la.md)** — 主升格枢纽
2. **[Disney Holotile](../../wiki/entities/disney-holotile.md)** — Immersive 硬件切片
3. 已有论文/方法页交叉：Olaf、ReActor、VMP、BDX 索引、Robot Motion Diffusion Model、Open Duck、Newton、Generative Motion Rig（Studios 站点，见 [disney-generative-motion-rig.md](disney-generative-motion-rig.md)）

## 推荐继续阅读

- [Research 总览](https://la.disneyresearch.com/research/)
- [Publications](https://la.disneyresearch.com/publication/)
- [Holotile](https://la.disneyresearch.com/holotile/)
