# sc-spec-driven-development-files（DeepLearning.AI × JetBrains 伴学仓）

- **标题：** Spec-Driven Development with Agentic Coding Assistants（伴学代码）
- **类型：** repo / course-materials
- **链接：** <https://github.com/https-deeplearning-ai/sc-spec-driven-development-files>
- **课程页：** <https://www.deeplearning.ai/courses/spec-driven-development-with-coding-agents/>
- **入库日期：** 2026-09-27
- **核查日期：** 2026-12-03
- **固定版本：** [4a9c2ac8](https://github.com/https-deeplearning-ai/sc-spec-driven-development-files/tree/4a9c2ac8cdac38a6689b65512461dde614487650)
- **核对范围：** 根 README 全文（逐节快照、目录、依赖）和 Video08 的 [requirements](https://github.com/https-deeplearning-ai/sc-spec-driven-development-files/blob/4a9c2ac8cdac38a6689b65512461dde614487650/Video08_Feature_Validation/specs/2026-03-30-hello-hono/requirements.md)、[validation](https://github.com/https-deeplearning-ai/sc-spec-driven-development-files/blob/4a9c2ac8cdac38a6689b65512461dde614487650/Video08_Feature_Validation/specs/2026-03-30-hello-hono/validation.md) 全文；不是逐行代码审计或运行验证。
- **通读：** 已完成
- **一句话说明：** AgentClinic 示例项目按视频分文件夹快照；含 constitution/spec 模板、逐视频 prompts、changelog 与 feature-spec **agent skills**。

## 为什么值得保留

- **可复现 SDD 工作流：** 从空 scaffold → constitution → Phase 1/2 feature → MVP → legacy 重建 → 自定义 skill，每步有 **起始树 + prompts.md**。
- **与机器人侧同构：** 真机/仿真 [autoresearch harness](../../wiki/queries/real-robot-policy-autoresearch-harness.md) 也依赖 **written spec + verify**；本仓是通用软件侧的教科书式模板。

## 目录结构（README 摘要）

| 路径 | 用途 |
|------|------|
| `Video05_*` … `Video14_*` | 各视频 **起始** 完整项目态（AgentClinic，TypeScript / Hono） |
| `prompts/` | 全课程编号 prompt 合集 |
| `skills/` | 可复用 agent skills（如 changelog、feature-spec） |
| `example_specs/` | 规格文档范例 |

**建议跟做：** 从 Video 5 起顺序构建；或 `cp -r VideoNN_* my-agentclinic && npm install` 跳章。

## 公开状态与许可

- **公开可读。** 固定版本未见 LICENSE / COPYING 文件，未核实允许复制、再分发或商用的许可。

## 对 wiki 的映射

- [course-spec-driven-development-coding-agents](../../wiki/entities/course-spec-driven-development-coding-agents.md)
- [Agentic Coding 软件工程基础](../../wiki/concepts/agentic-coding-software-fundamentals.md)

## 运行入口复核（2026-12-07）

**不适用**。仓库按课节提供独立练习与前端样例，课程方法没有统一运行入口。

- [https-deeplearning-ai/sc-spec-driven-development-files，提交 4a9c2ac8](https://github.com/https-deeplearning-ai/sc-spec-driven-development-files/tree/4a9c2ac8cdac38a6689b65512461dde614487650)
- [`README.md`](https://github.com/https-deeplearning-ai/sc-spec-driven-development-files/blob/4a9c2ac8cdac38a6689b65512461dde614487650/README.md)
- [`Video05_Creating_the_Constitution/package.json`](https://github.com/https-deeplearning-ai/sc-spec-driven-development-files/blob/4a9c2ac8cdac38a6689b65512461dde614487650/Video05_Creating_the_Constitution/package.json)
