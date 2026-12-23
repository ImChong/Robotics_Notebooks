# Keep-Tech/MoveBench

- **类型：** repo / benchmark / evaluation-tools / sports-and-health-coaching
- **链接：** <https://github.com/Keep-Tech/MoveBench>
- **核对日期：** 2026-12-23（仓库 `pushed_at: 2026-12-22T08:21:38Z`，`51 stars` / `4 forks`，默认分支 `main`）
- **关联论文：** [arXiv:2610.26185](../papers/movebench_arxiv_2610_26185.md)（`MoveBench: A Rubric-Based Benchmark for Evaluating Large Language Models in Sports and Health Coaching`）
- **配套数据集：** [KeepaceAI/MoveBench](../datasets/keepaceai-movebench.md)
- **许可：** 数据集、评分细则、参考答案与文档为 **CC BY 4.0**；`LICENSE` 声明 Python 脚本与工作流源码为 MIT 并指向 `LICENSE-CODE`（截至核对日仓库根目录下**未见 `LICENSE-CODE` 文件**，HTTP 404）。
- **核对范围：** `README.md`、`CHANGELOG.md`、`CITATION.cff`、`LICENSE`、`leaderboard.json`、`data/manifest.json`、`docs/SCHEMA.md`、`docs/SUBMISSION_EN.md`、`tools/validate.py`、`tools/run_student.py`、`tools/api_client.py`、`tools/validate_pr.py`。
- **通读：** 已完成
- **开放状态：** **部分开源** — 公开 Release 1 的 **80 道中文题子集**（含 GitHub 端 `benchmark.json` / `test.jsonl` 中的 rubric、参考答案与 MCQ 标准答案）、作答生成脚本及 PR 校验脚本；**未开源**完整 809 题全集、三评委私有判分实现、Judge prompts、API 配置与造题/质检管线。
- **沉淀到 wiki：** 是 → [MoveBench 论文实体](../../wiki/entities/paper-movebench.md)

## 仓库目录与实际入口

| 路径 | 作用 |
|---|---|
| `data/questions.json` | 仅题目输入（80 题：`problem_id` / `problem` / `domain` / `question_format`），无答案与 rubric |
| `data/benchmark.json` / `data/test.jsonl` | 80 题完整记录（含 464 条 rubric、29 条非空 OQ 参考答案、30 条 MCQ 标准答案） |
| `data/submission_template.json` | 80 题答案提交模板（绑定 `dataset_version: release-1` 与 `dataset_sha256`） |
| `data/manifest.json` | 文件 SHA-256 清单与版本元数据（`dataset_sha256: a1d949e5...`） |
| `tools/run_student.py` | 仅依赖 Python 3.10+ 标准库：读取 `questions.json`，经 OpenAI 兼容 API（`STUDENT_API_KEY`）逐题生成答案并断点续写 JSON |
| `tools/api_client.py` | 最小 HTTP 客户端（拒绝重定向、仅允许 HTTPS 或 loopback、最多 3 次指数退避重试、原子写入 JSON） |
| `tools/validate.py` | 校验 `data/manifest.json` 校验和、题数与 ID 唯一性；传 `--submission` 时校验元数据、选项字母格式（MCQ 首行仅字母）与完整度 |
| `tools/validate_pr.py` | GitHub Actions 调用（`.github/workflows/validate-submissions.yml`）：从 base 分支检查 PR 新增/修改的 `submissions/*.json` |
| `leaderboard.json` | 截至核对日 `entries: []`（空数组），且 `dataset_sha256` 为 `3d5a7ebc...`，与 `data/manifest.json`（`a1d949e5...`）**不一致** |

## 公开子集 Release 1（80 题）分布

| 场景（Domain） | 开放题（OQ） | 选择题（MCQ） | 合计 |
|---|---:|---:|---:|
| PG（训练方案） | 17 | 9 | 26 |
| DA（运动数据分析） | 15 | 14 | 29 |
| QA（知识问答） | 18 | 7 | 25 |
| **合计** | **50**（含 464 条 rubric） | **30**（11 单选 / 19 多选） | **80** |

## 关键发现与注意点

- **数据污染声明：** 仓库 README 明确标注 GitHub 已公开评分细则、参考答案与选择题标准答案，**Release 1 不是未曝光留出集**，公开成绩仅供参考。
- **榜单差异：** `README.md` 展示 10 个模型在 80 题公开子集上的重算分数（Claude Opus 5.5 `0.897`、Qwen3.8-Max `0.886`、GLM-5.3 `0.878` 等），与论文 809 题全量结果不可混用；且 `leaderboard.json` 目前为空且 SHA-256 与 `data/manifest.json` 不匹配。
- **入口链接状态：** `data/manifest.json` 的 `repository` 字段仍指向旧路径 `https://github.com/SatoSakula/MoveBench`；`README.md` 所列 `https://mb.keepace.ai/` 于 2026-12-23 实测返回 AliyunOSS `403 AccessDenied`。
- **历史版本提醒：** `CHANGELOG.md` 注明更早的 release 曾为 140 题分布，与当前 80 题模板不兼容。
