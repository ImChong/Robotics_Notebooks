# RUHL 官方项目页归档（How far can pure Python go in simulated dual-arm manipulation?）

- **类型：** 官方项目博客 / 技术发布页
- **标题：** How far can pure Python go in simulated dual-arm manipulation?（Robot-Use Heuristic Learning, RUHL）
- **作者：** Xingwu Zhang（湖南大学，个人主页：<https://xwzhang221.github.io/>）
- **发布日期：** 2026-12-30
- **项目页：** <https://xwzhang221.github.io/RUHL/>
- **代码：** <https://github.com/xwzhang221/RUHL>（MIT License，**已开源**）
- **相关引用：** [Heuristic Learning](https://trinkle23897.github.io/beating-neural-nets/) · [RoboDojo](https://robodojo-benchmark.com/) · [Code as Policies](https://code-as-policies.github.io/) · [ASPIRE (2607.00272)](https://arxiv.org/abs/2607.00272) · [SimEX (2609.38982)](https://arxiv.org/abs/2609.38982)
- **论文：** 无独立 arXiv 论文（截至 2026-12-31 项目页与仓库仅发布项目博客、源代码与 harness）
- **核查日期：** 2026-12-31
- **核对范围：** 抓取并通读 `https://xwzhang221.github.io/RUHL/` 全部正文章节（Introduction、Heuristic learning loop、Pure-code inference stack、Results、Full 46-configuration verified Seed-0 breakdown、Reproducing RUHL、References），并核对作者个人主页 `https://xwzhang221.github.io/` 的机构与身份信息。未播放页内回放视频文件，未复跑 Isaac Sim。
- **通读：** 已完成

## 开源状态核查（步骤 2.5）

- **代码：** **已开源** — [xwzhang221/RUHL](https://github.com/xwzhang221/RUHL)（MIT License），含 33 个纯 Python 运行时模块、离线单元测试、静态合规检查脚本、在线隔离诊断 harness 与全部提示词模板。
- **权重：** 不适用（推理时零神经网络、零预训练权重）。
- **数据：** 无独立发布数据集；依赖外部官方 [RoboDojo](https://robodojo-benchmark.com/) 仿真环境与资产。

## 46 配置 Seed-0 评测明细与算术复核

作者声明：使用单次编程智能体 20x 周额度，在 RoboDojo Agent 赛道 Seed 0 上完成 46/46 配置（1,700 回合：Memory/Precision/Long-Horizon 每任务 50 回合，Generalization 每对 25 base + 25 random），自报四维平均 **90.66%**、整回合成功率 **85.19%**。

| 维度 | 配置数 | 回合数 | 自报均值 | 本地重算均值 |
|---|---:|---:|---:|---:|
| Memory | 6 | 300 | 97.33% | 97.3333% |
| Precision | 8 | 400 | 94.91% | 94.9125% |
| Long-Horizon | 8 | 400 | 85.90% | 85.9000% |
| Generalization（base 12 + rand 12） | 24 | 600 | 84.49% | 84.4917%（base 89.0333% / rand 79.9500%） |
| **四维等权平均** | **46** | **1,700** | **90.66%** | **90.6594%** |

- 阈值计数核对：`>=90%` 为 **29/46**，`>=80%` 为 **38/46**，与项目页一致。
- **无法复核项：** 明细表仅含各配置 `Mean Score`，不含各配置 `SR`（二元成功率），故无法从公开表独立重算 **85.19%**。
- 显著掉分与短板项：
  - `hang_mugs`: base 74.4% → rand 38.0%（-36.4 pp）
  - `sweep_blocks`: base 76.0% → rand 44.0%（-32.0 pp）
  - `make_toast`: base 93.0% → rand 70.0%（-23.0 pp）
  - `stack_bowls`: base 62.6% → rand 88.6%（+26.0 pp，随机化反而高于基础）
  - Long-Horizon 较低项：`fill_egg_holder` 54.5%、`fill_pen_holder` 71.1%、`organize_table` 82.0%。

### 分任务 Mean Score 全表（抄自项目页）

- **Memory（各 50 ep）：** `cover_blocks` 100.0%、`imitate_sorting_sequence` 100.0%、`match_and_pick_from_conveyor` 98.0%、`press_by_number` 96.0%、`swap_T` 96.0%、`swap_blocks` 94.0%。
- **Precision（各 50 ep）：** `plug_in_charger` 98.0%、`insert_tubes` 96.4%、`insert_key` 96.3%、`play_Xylophone` 96.0%、`pour_balls_into_vase` 96.0%、`fasten_screws` 94.4%、`build_tower` 93.4%、`deposit_coin` 88.8%。
- **Long-Horizon（各 50 ep）：** `play_tic_tac_toe` 100.0%、`put_bottles_into_dustbin` 96.4%、`make_kong` 96.0%、`play_stacking_toy` 95.2%、`classify_objects` 92.0%、`organize_table` 82.0%、`fill_pen_holder` 71.1%、`fill_egg_holder` 54.5%。
- **Generalization（每对 25 base + 25 rand）：** `arrange_largest_number` 95.2% / 100.0%、`stack_blocks` 100.0% / 89.8%、`pack_objects_into_box` 100.0% / 89.0%、`push_T` 96.0% / 92.0%、`pour_liquid_into_cup` 100.0% / 88.0%、`sort_nesting_dolls_by_size` 96.0% / 92.0%、`fold_clothes` 90.4% / 85.6%、`store_laptop_and_headphones` 84.8% / 82.4%、`make_toast` 93.0% / 70.0%、`stack_bowls` 62.6% / 88.6%、`sweep_blocks` 76.0% / 44.0%、`hang_mugs` 74.4% / 38.0%。

## 对 wiki 的映射

- [RUHL 实体页](../../wiki/entities/ruhl.md)
- [RUHL 官方源码归档](../repos/ruhl.md)
- [SourceMind 微信报道归档](../blogs/wechat_sourcemind_ruhl_2026-12-31.md)
