# Stanford CS329Z course code · 公开代码与评测题组织核对

- **官方组织：** https://github.com/cs329z（共 **5** 个公开仓库，组织创建于 2026-07-20）
- **项目页：** https://cs329z.stanford.edu/
- **HW2 画廊页：** https://cs329z.stanford.edu/hw2-submissions/
- **课程归档：** [CS 329Z](../courses/cs329z-engineering-ai-agents.md)
- **核对日期：** 2026-12-23（前次代码实测：2026-11-27）
- **核对范围：** 通过 GitHub API 逐仓核对 `cs329z` 组织全部 5 个公开仓库的 HEAD 提交、README、LICENSE 文件、Release 与更新状态；核对 `hw2-submissions` 全部 104 个 `tasks/` 目录、104 个 `manifests/` JSON 及 `v1` Release 的 104 个 zip 附件，并拉取全部 104 份 `task.toml` 汇总难度与类别分布（另抽样核对 5 份 manifest 的试验结果）。因 `hw2-submissions` 仓库体积约 464,516 KB（~454 MiB），未整体克隆本地；未调用商业模型、启动 Temporal、运行 Harbor/Docker 或接入真实日历。
- **通读：** 已完成

## 全部 5 个公开仓库（2026-12-23 快照）

| 仓库 | 固定提交（提交时间 UTC） | 许可证（实查 `LICENSE` 文件） | 星 / Fork | 包含与不包含 |
|---|---|---|---|---|
| [cs329z.github.io](https://github.com/cs329z/cs329z.github.io) | [`b8b16d9`](https://github.com/cs329z/cs329z.github.io/tree/b8b16d968785d8e25049d7c51b355ecbec207e1b)（2026-12-20） | **无 `LICENSE` 文件** | 55 / 14 | 课程静态站源码（Flask + Jinja2 + Frozen-Flask），含 `data/staff.json`、`schedule.json`、`deadlines.json`、`paper_videos.json` 与 `pages/*.md`。 |
| [assignment1-harness](https://github.com/cs329z/assignment1-harness) | [`95f4cb7`](https://github.com/cs329z/assignment1-harness/tree/95f4cb7bfe28a27a7cf5bcb1eccb1aaaf1385eb3)（2026-11-10） | **MIT**（`Copyright (c) 2026 cs329z`） | 283 / 140 | HW1 起步仓：讲义 `cs329z_assignment1_harness.pdf`、企业邮件归档 `data/emails.jsonl.gz`（19 MB）、类型与 adapter 骨架、测试。核心接口故意未实现；确定性测试用 `ScriptedLM` 替身，`pytest -m live` 另有真实模型成本。 |
| [lecture5-frameworks](https://github.com/cs329z/lecture5-frameworks) | [`4e41828`](https://github.com/cs329z/lecture5-frameworks/tree/4e418289b3032cb960984250395525eb91ae25c2)（2026-10-07） | **MIT**（`Copyright (c) 2026 cs329z`） | 51 / 32 | Lecture 5 可运行教学仓：`lecture5.ipynb`、TinyCal、合成邮件（Python 3.12）。完整 Notebook 模型段需 provider 凭据，TinyCal 仅需标准库。 |
| [assignment2-evals](https://github.com/cs329z/assignment2-evals) | [`3a649d8`](https://github.com/cs329z/assignment2-evals/tree/3a649d8da0dc6cb0422e6ce7ce7068c3b98be1db)（2026-11-10） | **MIT**（正文为标准 MIT，GitHub API 因版权行附带人名括号显示 `NOASSERTION`） | 71 / 37 | HW2 起步仓：Harbor 示例任务 `tasks/humaneval-0/`、`pinned_agent.py`、`check_submission.py`、`writeup/` 模板与讲义。旧仓库名 `assignment2-harness` HTTP 301 重定向至此。 |
| [hw2-submissions](https://github.com/cs329z/hw2-submissions) | [`888b929`](https://github.com/cs329z/hw2-submissions/tree/888b9290ea9a360fd03f954a45fa2f0e3d491159)（2026-11-29） | **无 `LICENSE` 文件**（匿名公开供同行评审） | 1 / 3 | HW2 学生提交的 **104 道** Harbor 评测任务（仓库体积约 464,516 KB，含 `v1` Release 同名 104 个 zip）。 |

## `hw2-submissions` 104 道评测题核验摘要

- **数量交叉核验（精确一致）：** `tasks/` 共 **104** 个任务目录、`manifests/` 共 **104** 份 JSON（与 `tasks/` 文件名集合 1:1 完全一致）、Release [`v1`](https://github.com/cs329z/hw2-submissions/releases/tag/v1)（2026-11-29T21:21:51Z 发布）共 **104** 个 `.zip` 附件。
- **单题结构：** 每个 `tasks/<task-id>/` 目录是一个 [Harbor](https://github.com/laude-institute/harbor) 任务，包含 `instruction.md`、`task.toml`、`environment/`、`tests/`、`solution/`、`report.pdf` 及 `artifacts/`（oracle 运行 + 5 次 `mini-SWE-agent` + Gemini 3.8 Flash 试验轨迹）。提交内容已匿名化并对日志中的 API Key 与本地路径脱敏。
- **许可证边界：** 该仓库**未包含任何开源 `LICENSE` 文件**，README 声明为面向同行评审公开的学生提交，因此在二次分发、商业用途或并入公开基准前需注意版权与授权风险（不同于 MIT 许可的 `assignment1-harness`、`lecture5-frameworks`、`assignment2-evals`）。
- **元信息分布（全量 104 份 `task.toml`，0 读取错误）：**
  - `difficulty`（自由文本，无强制枚举）：`hard` 72、`medium` 16、缺失 8、`unknown` 3、`unmeasured` 1、`intermediate` 1、`uncalibrated` 1、`unvalidated` 1、`challenging` 1。
  - 高频 `category`：`software-engineering` 20（另见 `software engineering` 1）、`data-processing` 6、`debugging` 6、`data-engineering` 5、`reverse-engineering` 5、`data-analysis` 5、缺失 4、`planning` 3、`optimization` 2、`code-migration` 2、`data-science` 2、`personal-assistant` 2、`data-extraction` 2，其余分散在各专业领域。
- **与机器人/控制/CAD/评测最相关的代表任务（已读 `task.toml`）：**
  - `chefbot-breakfast`（`robot-programming`，`hard`）：不稳定厨房机器人在陈旧地图与人员扰动下的闭环做早饭控制器（抽样 manifest：5 次 Gemini 试验中 1 次 reward=1.0、4 次 0.0）。
  - `resilient-autonomous-control`（`autonomous-control`，`hard`）：执行命令静默失败与相机延迟/丢帧下的 MiniGrid 状态估计、导航与操作控制器（抽样 manifest：5 次 Gemini 中 2 次 reward=1.0、4 次出现 `AgentTimeoutError`）。
  - `robust-landing-controller`（`control-engineering`，`hard`）：最小推力 50%、单次点火的二维火箭抗风/参数扰动着陆制导控制律（抽样 manifest：5 次 Gemini 中 1 次 reward=1.0、4 次出现 `AgentTimeoutError`）。
  - `scan-to-cad-bracket`（`cad`，`hard`）：从带噪、任意位姿 STL 扫描重建参数化 FreeCAD 电机支架模型（抽样 manifest：5 次 Gemini 为 1.0/0.8/0.8/0.0/0.0）。
  - 其他邻近任务：`gnss-higher-order-iono`（GPS L1/L2 高阶电离层延迟物理建模）、`flash-kv`（NOR Flash 掉电一致性嵌入式存储）、`memscore`（记忆评测打分器黑盒逆向，抽样 5/5 reward=0.0）、`predict-own-success`（轨道预测任务上的自我成功率校准）、`torchtrt-lowering-latency`（Torch-TensorRT 注意力算子降级）、`k8s-gpu-frag-scheduler`（K8s GPU 碎片优化调度）、`walker-fine-zones`（逆建模）。

## 离线实测记录（2026-11-27）

离线实测：令 `tinycal.server.make_server(0)` 只监听临时回环端口，给它临时 JSON 文件与虚构事件；通过真实 SDK 校验空日历、半小时事件、空档、修改、无效日期、文件写入及删除，共 7 项通过。未使用用户数据或课程账号。真实运行时序见 [课程节点](../../wiki/entities/stanford-cs329z-engineering-ai-agents.md)。
