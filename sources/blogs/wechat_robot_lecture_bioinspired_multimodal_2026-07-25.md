# Science Robotics最新综述｜一文读懂仿生多模态机器人如何「七十二变」
- **核对范围：** 已通读仓库本地原始抓取正文（sources/raw/wechat_robot_lecture_bioinspired_multimodal_2026-07-25/），核对原文架构与结论。
- **通读：** 已完成

> 来源归档（blog / 微信公众号）

- **标题：** Science Robotics最新综述｜一文读懂仿生多模态机器人如何“七十二变”
- **类型：** blog
- **作者：** 机器人大讲堂（微信公众号）
- **原始链接：** https://mp.weixin.qq.com/s/U-6QiMO1Au_77R6fKDQFBg
- **发表日期：** 2026-07-25（抓取 frontmatter：`2026-07-25 08:00:00`）
- **入库日期：** 2026-07-25
- **抓取方式：** [Agent Reach](https://github.com/Panniantong/Agent-Reach) v1.5.0 + `wechat-article-for-ai`（Camoufox）；`--no-images`；Jina Reader 对微信链接触发 CAPTCHA，未采用
- **原始抓取落盘：** [`sources/raw/wechat_robot_lecture_bioinspired_multimodal_2026-07-25/`](../raw/wechat_robot_lecture_bioinspired_multimodal_2026-07-25/)
- **一句话说明：** 对 Ren et al. *Bioinspired multimodal robotics*（Science Robotics 2026）的中文深度导读：三阶段历史、六大设计权衡、五项指标公式与样机数值、模态切换分类、以及「全局规划 / 执行 / 多模态感知」一体化架构。
- **对应论文：** [`bioinspired_multimodal_robotics_scirobotics_2026.md`](../papers/bioinspired_multimodal_robotics_scirobotics_2026.md)

## 核心摘录（归纳，非全文）

### 作者与机构（推文披露）

- **通讯脉络：** 北京航空航天大学 **文力** 教授团队牵头；联合 EPFL **Auke Ijspeert**、**Jamie Paik**，大连理工大学 **刘行健**，清华大学 **张一慧**。
- **共同一作：** 任子宇、朵有宁、徐浩原（北航）。
- **资助：** 国家重点研发计划、国家自然科学基金等。

### 定义（比摘要更完整）

仿生多模态机器人 = 在同一平台上集成 **至少两种运动模态**，**或** 同时具备移动与操作能力；其中 **至少一种模态受生物启发**，并能在不同模态之间切换。

### 三阶段发展历程

| 阶段 | 时间 | 特征 | 代表 |
|------|------|------|------|
| 工程化集成 | 1959–20 世纪末 | 独立驱动模块堆叠 | MOBOT Mark I、WABOT-1、Odex I |
| 仿生多模态设计 | 21 世纪初 | 形态自适应 / 多模态嵌入本体 | PolyBot（2000）、AZIMUT（2003，正式提出 Multimodal Robot） |
| 计算智能 + 物理智能融合 | 21 世纪初–今 | 自建模 / CPG / 分层 RL + 软体磁控等 | 连续自建模（2006）、仿蝾螈 CPG（2007）、轮足分层 RL（2024）、微型磁控软体（2018） |

### 六大设计权衡

空间分配、质量特性（跨模态死重）、模态协同（易性能抵消）、刚度矛盾、驱动冲突、变形能力。

### 五项指标：定义读法 + 样机数值（推文表 1 复述）

| 指标 | 读法要点 | 推文给出的样机数值 |
|------|----------|-------------------|
| **Nmode** | 域 × 构型 × 模态计数；越高通用性越强 | Tribot：5 种运动 → **Nmode=5** |
| **MCM** | \(M_n - M_{n-1}\)；越低集成越划算 | ANYmal 加轮：质量增量约 **0.38** → MCM=0.38 |
| **CRP** | 跨模态共享部件占比；越高冗余越少 | 深海变构形：两组手性驱动共用 → **CRP=0.4**；片状磁控软体全部件适配所有模态 → **CRP=1** |
| **Tij** | 模态 i→j 切换成本矩阵（时间/能量） | 空–水吸附机器人：空→水 **0.13 s**，水→空 **0.35 s** |
| **PI** | 多模态协同相对单模态最佳性能的提升比；**PI>1** 才算互促 | Hopcopter：续航 379 s→1246 s → **PI=3.29** |

### 模态切换分类

- **是否结构变换：** 无结构变换（仅改控制/步态）vs 结构变换。
- **结构变换细分（nM–mM）：** 0M–1M、1M–1M、1M–MM、MM–MM。
- **主动 / 被动：** 主动驱动切换 vs 环境刺激触发。
- **领域空白：** 现有工作集中于主动 + 1M–1M / 1M–MM；**0M–1M** 与 **MM–MM** 鲜见。

### 自主规划及控制三模块架构

1. **全局规划（大脑）：** 任务目标 + 环境模型 → 路径与模态序列；展望 VLA / 世界模型端到端全局规划。
2. **执行（小脑）：** 分层控制（可解释、可靠）vs 端到端策略（感知→整机指令，泛化更强）。
3. **多模态感知（感官）：** 本体状态 + 外部环境，闭环反馈。

### 设计三范式（与摘要一致，推文补案例）

- 柔性材料与结构（含变刚度 / SMP）
- 结构复用（抬高 CRP；例 M4 四肢兼腿/轮/桨）
- 集群协同涌现（异构无人机+车；同构蜗牛启发集群）

## 对 wiki 的映射

- 主沉淀：**[`wiki/entities/paper-bioinspired-multimodal-robotics.md`](../../wiki/entities/paper-bioinspired-multimodal-robotics.md)** — 补全定义、三阶段历史、六权衡、指标数值例、切换分类、三模块架构
- 论文源：**[`sources/papers/bioinspired_multimodal_robotics_scirobotics_2026.md`](../papers/bioinspired_multimodal_robotics_scirobotics_2026.md)**
- 实例交叉：深海 CRP、空–水 Tij、轮足 MCM → 对应既有实体页

## 可信度与使用边界

- 本文为 **第三方公众号导读**，数值与分类来自对综述的复述；公式以图片形式出现，本归档只保留文字定义与样机数字。
- 空–水切换时间（0.13 / 0.35 s）与本库印鱼页既有「0.35 s」叙事需对照原文方向；此处按推文标注双向，不覆盖既有实体页主数字。
- 文末企业专辑链接与论文无关，**不入库 wiki**。

## 当前提炼状态

- [x] 公众号正文抓取与 raw 归档
- [x] 核心摘录写入本页
- [x] 升格补全 wiki 实体页与论文 source
