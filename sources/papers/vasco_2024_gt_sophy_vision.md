# A Super-human Vision-based Reinforcement Learning Agent for Autonomous Racing in Gran Turismo（RLC 2024 / Vision GT Sophy）

> 论文来源归档（ingest）

- **标题：** A Super-human Vision-based Reinforcement Learning Agent for Autonomous Racing in Gran Turismo
- **缩写：** Vision GT Sophy
- **类型：** paper / autonomous-car-racing / visual-rl / asymmetric-actor-critic / qr-sac
- **作者：** Miguel Vasco、Takuma Seno、Kenta Kawamoto、Kaushik Subramanian、Peter R. Wurman、Peter Stone
- **机构：** KTH、Sony AI、UT Austin
- **会议：** *Reinforcement Learning Conference (RLC)*，2024（arXiv:2406.12563v1）
- **arXiv：** <https://arxiv.org/abs/2406.12563>
- **PDF：** <https://arxiv.org/pdf/2406.12563v1>
- **代码：** **未开源**（基于 Sony / Polyphony Digital 专有 GT7 仿真接口）。
- **核对范围：** 主文全篇通读（§1–§6：非对称 QR-SAC、64×64×3 第一人称视觉编码 + 17 维本体感觉输入、Monza / Tokyo / Spa 三条赛道对比 >130,000 人类玩家在线榜）
- **通读：** 已完成
- **入库日期：** 2026-11-30
- **一句话说明：** 通过**非对称 Actor-Critic（Asymmetric QR-SAC）**让 Critic 在训练期利用 531 维全局特权赛道信息、Actor 在推理期仅凭 `64×64×3` 第一人称 RGB 图像与 17 维本体感在 10 Hz 下驾驶 GT7 赛车，在 Monza、Tokyo 与 Spa 三条赛道击败超 13 万在线人类车手榜 Top 成绩。

---

## 核心摘录（来自论文全文）

### 1. 从特权状态（Nature 2022）走向纯视觉驾驶的关键架构跨越

- **Actor（部署仅可观测）：** 每步（10 Hz）只看车载第一人称视角 **`64×64×3` RGB 图像**（经 3 层 CNN + 空间特征融合）+ **17 维本车本体状态**（车速、角速度、当前挡位、前一拍舵角/油门刹车动作等），完全不能读取官方赛道全局点、距边线真值或前方弯道距离表。
- **Critic（训练特权）：** 训练时输入 **531 维全局特权状态** \(\mathbf{o}_g \in \mathbb{R}^{531}\)（含未来高精度 3D 赛道中心线/路肩点云采样、完整速度侧滑状态等），使用 **QR-SAC** 为纯视觉 Actor 提供精确稳定的低方差优势估计。

### 2. 实验结论与视觉竞速瓶颈分析

- **对比 >130,000 人类玩家的官方计时赛榜（GT7 Sport Time Trial）：** 在 **Monza**、**Tokyo Expressway**（复杂墙体反光）及 **Spa-Francorchamps**（高落差盲弯 Eau Rouge）三条赛道均优于超过 130,000 名在线人类玩家的领先成绩，同时明显甩开无非对称 Critic 的纯端到端视觉 RL 与单输入视觉 CNN 基线。
- **消融揭示的视觉控制极限：** 在发车入弯与低纹理长直道距离误判处，纯 64×64 像素图像在高速（>250 km/h）刹车点识别的像素粒度误差是限制其彻底追平全特权 Nature 2022 Oracle GT Sophy 的主要原因。

## 对 wiki 的映射

- 实体页：[GT Sophy](../../wiki/entities/paper-gt-sophy.md)
- 任务页：[自主赛车竞速](../../wiki/tasks/autonomous-car-racing.md)
- 纵深路线：[AI 竞速赛车纵深路线](../../roadmap/depth-car-racing.md) Stage 5
