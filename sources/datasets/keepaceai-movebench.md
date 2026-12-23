# KeepaceAI/MoveBench（Hugging Face 数据集与配套空间）

- **类型：** dataset / huggingface / leaderboard-space / sports-and-health-coaching
- **主数据集：** <https://huggingface.co/datasets/KeepaceAI/MoveBench>（`public`、`gated: false`、`CC BY 4.0`、中文、`lastModified: 2026-12-07T04:34:28.000Z`）
- **关联标注集（受控）：** <https://huggingface.co/datasets/KeepaceAI/MoveBench-Rubrics>（`gated: manual`，需登录申请访问；数据卡称仅含 80 道公开题的 30 条选择题答案与 464 条开放题 rubric，不含题干与开放题参考答案，按 `problem_id` 关联）
- **全量榜单 Space：** <https://huggingface.co/spaces/KeepaceAI/MoveBench-Full-Leaderboard>（`public`、`sdk: static`、2026-12-07 官方结果快照，含 `scores.csv` 共 29 条模型成绩；注：HF 数据卡正文链接 `KeepaceAI/MoveBench-Leaderboard` 已失效，实际公开 Space 名称为 `MoveBench-Full-Leaderboard`）
- **关联论文与代码：** [arXiv:2610.26185](../papers/movebench_arxiv_2610_26185.md) · [Keep-Tech/MoveBench](../repos/movebench.md)
- **官方主页：** <https://keepace.ai/>（HTTP 200，标题 `Keepace.ai - 运动健康大模型`）
- **核对范围：** Hugging Face API 元数据、主仓库 `README.md`、`manifest.json`、`eval.yaml`、文件树、`MoveBench-Rubrics` API 权限状态，以及 `MoveBench-Full-Leaderboard` 的 `README.md` 与 `scores.csv`（核对日：2026-12-23）。
- **通读：** 已完成
- **沉淀到 wiki：** 是 → [MoveBench 论文实体](../../wiki/entities/paper-movebench.md)

## 与 GitHub 仓库的开放边界差异

| 维度 | `KeepaceAI/MoveBench`（HF 主分支） | `Keep-Tech/MoveBench`（GitHub `main`） |
|---|---|---|
| 题目内容 | **仅题目**（80 道中文题：`questions.json`、`questions_test.jsonl`） | 含 `questions.json`（仅题）**及** `benchmark.json` / `test.jsonl`（完整记录） |
| Rubric / 答案 | 不在主仓库；拆分为 **人工审批 gated** 的 `MoveBench-Rubrics`（不含 OQ 参考答案） | 直接包含 464 条 rubric、29 条非空 OQ 参考答案、30 条 MCQ 标准答案 |
| `choices` 格式 | `questions_test.jsonl` 为 `{label, text}` 列表 | `questions.json` 为选项字母到文本的字典映射 |
| 评分代码 | 不含 Judge prompts、API 配置或评分脚本 | 不含 Judge prompts、API 配置或评分脚本（仅生成与结构校验） |

`manifest.json` 字段记录 `hf_distribution: questions-only-20261027`，溯源提交 `33de60705081867e156fac5cd5dd4d5b20ce3fac`，`questions.json` 与 `submission_template.json` 的 SHA-256 与 GitHub `data/manifest.json` 一致。

## 统计口径与榜单快照核对（重要）

本项目中存在**三套不同口径/时间的成绩表**，不得混为一谈：

1. **论文 arXiv v4（2026-11-11）**：809 题全量研究集、15 个模型（最高 `Claude 4.6 Opus` `0.943`）。
2. **Release 1 公开子集榜单（GitHub / HF README）**：80 道公开中文题重算分数、10 个模型（最高 `Claude Opus 5.5` `0.897`，最低 `MiMo-V2.6-Pro` `0.837`；8/10 模型 MCQ 满分 30/30）。
3. **HF Space `MoveBench-Full-Leaderboard`（`scores.csv`，2026-12-07 快照）**：全量榜单共 **29 行模型记录**（HF 数据卡仍写「25 models」），涵盖综合总分、体验、安全、专业、数据解读、训练方案、知识问答、单选、多选、开放场景题十列；前五为 **Qwen4-Max（95.00）**、**Hy4（94.35）**、**GPT-5.2（92.40）**、**GLM-5.3（92.20）**、**Claude Opus 5.5（92.10）**；同名模型分值与论文 v4 不同（如 `Claude Opus 4.6` 在 Space 为 `91.20`、v4 论文为 `0.943`），表明后续榜单已更新版本或评分口径。

## 全量测试与联系

截至 2026-12-23，完整 809 题全量评测需联系维护方 `benchmarkcontact@keep.com` 由其团队私有执行。
