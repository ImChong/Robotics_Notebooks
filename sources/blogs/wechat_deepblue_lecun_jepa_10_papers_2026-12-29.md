# “彻底解决 JEPA” 之后，我们盘点了 LeCun 团队今年的十篇 JEPA 代表论文

> 来源归档（blog / 微信公众号）

- **标题：** “彻底解决 JEPA” 之后，我们盘点了 LeCun 团队今年的十篇 JEPA 代表论文
- **类型：** blog
- **公众号：** 深蓝AI
- **作者：** 深蓝学院（编辑：小小怪博士；审核：阿蓝）
- **原始链接：** https://mp.weixin.qq.com/s/aaTwj6D7HyL0_Qp6ILZqhA
- **发表日期：** 2026-12-29（文内标注 `Dec 29, 2026, 5:32 PM`）
- **入库日期：** 2026-12-29
- **抓取方式：** Orca 内置浏览器读取页面完整正文与元数据（无验证页拦截）
- **一句话说明：** 从 2026 年 12 月 “I’ve completely solved JEPA” 讨论切入，盘点 LeCun 及相关合作团队 2026 年 10 项 JEPA 代表性工作（覆盖可辨识性、稀疏表征、物体交互因果掩码、视频表征、轨迹拉直、层级规划、端到端像素世界模型与多重打靶规划）。

## 查重与文内条目 → 本库节点映射

| # | 文内项目 | arXiv / 一手入口 | 文内发表信息 | 本库节点 | 本次处理 |
|---|---|---|---|---|---|
| 0 | 引言：“I’ve completely solved JEPA” 讨论 | [INTACT-Zero](../../wiki/entities/intact-zero.md) / [open_solved_jepa](../../wiki/entities/open-solved-jepa.md) | — | 已有相关节点 | 复用，未改动 |
| 1 | When Does LeJEPA Learn a World Model? | [arXiv:2605.26379](https://arxiv.org/abs/2605.26379) | NeurIPS 2026 | [paper-when-does-lejepa-learn-world-model](../../wiki/entities/paper-when-does-lejepa-learn-world-model.md) | 已有节点（3/3），复用 |
| 2 | Rectified LpJEPA | [arXiv:2602.01456](https://arxiv.org/abs/2602.01456) | ICML 2026 | [paper-rectified-lpjepa](../../wiki/entities/paper-rectified-lpjepa.md) | 已有节点（3/3），复用 |
| 3 | Causal-JEPA | [arXiv:2602.11389](https://arxiv.org/abs/2602.11389) | ICML 2026 | [paper-causal-jepa](../../wiki/entities/paper-causal-jepa.md) | 已有节点（3/3），复用 |
| 4 | V-JEPA 2.1 | [arXiv:2603.14482](https://arxiv.org/abs/2603.14482) | arXiv 2026 | [paper-sa-2603-14482-v-jepa-2-1-unlocking-dense-features-in-video-sel](../../wiki/entities/paper-sa-2603-14482-v-jepa-2-1-unlocking-dense-features-in-video-sel.md) | 已有节点（3/3），复用 |
| 5 | LeVJEPA | [arXiv:2608.27395](https://arxiv.org/abs/2608.27395) | arXiv 2026 | [paper-levjepa](../../wiki/entities/paper-levjepa.md) | 已有节点（3/3），复用 |
| 6 | Temporal Straightening for Latent Planning | [arXiv:2603.12231](https://arxiv.org/abs/2603.12231) | ICML 2026 | [paper-temporal-straightening](../../wiki/entities/paper-temporal-straightening.md) | **本次新建**（通读 v3 全文 + 项目页 + 官方源码） |
| 7 | Hierarchical Planning with Latent World Models（HWM） | [arXiv:2604.03208](https://arxiv.org/abs/2604.03208) | CoRL 2026 | [paper-hwm-latent-world-model-planning](../../wiki/entities/paper-hwm-latent-world-model-planning.md) | 已有节点（3/3），复用 |
| 8 | H-JEPA | [arXiv:2610.06805](https://arxiv.org/abs/2610.06805) | arXiv 2026 | [paper-h-jepa-visual-planning](../../wiki/entities/paper-h-jepa-visual-planning.md) | 已有节点（3/3），复用 |
| 9 | LeWorldModel（LeWM） | [arXiv:2603.19312](https://arxiv.org/abs/2603.19312) | arXiv 2026 | [paper-lewm](../../wiki/entities/paper-lewm.md) | 已有节点（3/3），补充反向互链 |
| 10 | Multiple Shooting for Gradient-Based Planning with World Models（PALM） | [arXiv:2612.27954](https://arxiv.org/abs/2612.27954) | arXiv 2026 | [paper-palm-multiple-shooting-wm](../../wiki/entities/paper-palm-multiple-shooting-wm.md) | **本次新建**（通读 v1 全文；官方代码待发布） |

## 公众号观点与一手事实边界

- **二手综述定位：** 本文是深蓝AI 的编译盘点稿，将 10 项工作组织为“防坍塌—可辨识性—物体交互—视频表征—规划几何—层级抽象—多重打靶优化”主线，适合做导航线索，**不作为一手实验数值或录用状态的最终依据**。
- **“彻底解决 JEPA”引言核查：** 文中提及 12 月 “I’ve completely solved JEPA” 社媒讨论（浏览量千万级）及“小参数策略纯仿真训练完成操作任务、完整论文/代码/权重未完全公开”。本库已有 [INTACT-Zero](../../wiki/entities/intact-zero.md) 与 [open_solved_jepa](../../wiki/entities/open-solved-jepa.md) 记录具体开放状态与非官方复现边界。
- **新收录两篇的一手核对：**
  - **Temporal Straightening（2603.12231）**：arXiv 元数据确认 `ICML2026 Camera Ready`（v3, 2026-08-11）；项目页与官方 MIT 仓库已核实，且仓库 `UPDATES.md` 披露了 `dino_global` 掩码尺寸修复、PushT 角度规范化、train/val 划分修复及重跑后的 Table 1 数值。详见 [论文归档](../papers/temporal_straightening_arxiv_2603_12231.md) 与 [仓库归档](../repos/temporal-straightening.md)。
  - **PALM（2612.27954）**：arXiv v1（2026-12-17）正文确认仅评测开环规划与 2D 任务（Wall / PointMaze / PushT）；注意公众号文内“其中五篇已获 ICML、NeurIPS、CoRL 2026 录用”对应 #1/#2/#3/#6/#7，PALM 本身截至入库日为 arXiv 预印本且官方代码尚未公开。详见 [论文归档](../papers/palm_multiple_shooting_arxiv_2612_27954.md)。

## 相关归档

- 同公众号历史盘点（2026-10-20，11 篇 JEPA / 世界模型）：[wechat_deepblue_lecun_jepa_11_papers_2026-10-20.md](wechat_deepblue_lecun_jepa_11_papers_2026-10-20.md)
- 文内延展引用：`LeVJEPA`、`H-JEPA` 公众号往期解读（仅站内微信链接，本库已直接归档一手论文）
