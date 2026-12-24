# WBI-Arena 项目页（baai-aether.github.io/WBI-Arena）

- **核对范围：** 已读取官方项目页全文及全部链接（`https://baai-aether.github.io/WBI-Arena/`，HTTP 200），并核查 GitHub 仓库 `https://github.com/BAAI-AETHER/WBI-Arena` 的 `README.md` 与顶层目录列表（及旧名仓库 `https://github.com/BAAI-AETHER/ThorArena`）。
- **通读：** 已完成
- **项目名称：** WBI-Arena — *Benchmarking Humanoid Whole-Body Intelligence in Physical Interaction*（v1 原名 ThorArena）
- **URL：** <https://baai-aether.github.io/WBI-Arena/>
- **论文：** [arXiv:2607.06052v2](https://arxiv.org/abs/2607.06052v2) · [项目页 PDF](https://baai-aether.github.io/WBI-Arena/assets/WBI-Arena.pdf)（HTTP 200）
- **网页仓库：** <https://github.com/BAAI-AETHER/WBI-Arena>（README 明言 "This repository hosts the project website"；仅含 `.nojekyll`、`README.md`、`index.html`、`site.js`、`style.css`、`assets/`，**非可执行评测代码仓**）
- **代码与数据开放状态：** 宣称将开源 / 截至 2026-12-24 未发布（论文 §V 承诺后续公开 WBI-Arena 套件，但项目页和仓库均未提供评测代码、600 条人类运动—力序列或闭环场景下载链接）
- **核对日期：** 2026-12-24

## 页面要点核查

- **机构与版本：** BAAI & TUM，2026-12-16 · v2。
- **数据规模：** 力回放 600 条同步序列（6 任务 × 100）；闭环评测 10,080 回合（4 任务 × 3 难度 × 7 策略 × 2 WBC × 60 留出场景），总成功 2,497/10,080（24.8%）。
- **表格一致性：** 页面 Force replay 表与 4 项闭环任务成功率表（Box placement / Cart pushing / Pump pressing / Cart pulling）均与 arXiv v2 HTML 表 I、表 II 一致；匹配 rollout 图解（`milestones-box.webp`、`milestones-pump.webp`、`milestones-cart.webp`）口径亦与 §IV-D 一致。
- **关联归档：** [wbi_arena_arxiv_2607_06052.md](../papers/wbi_arena_arxiv_2607_06052.md) · [wiki/entities/paper-wbi-arena.md](../../wiki/entities/paper-wbi-arena.md)
