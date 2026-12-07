# Ponytail（DietrichGebert/ponytail）

> 来源归档

- **通读：** 已完成
- **本次通读范围（2026-12-07）：** [官方项目说明全文](https://github.com/DietrichGebert/ponytail/blob/ebd8654c2c627f721eb8f9c0d1bd4090a29f9e10/README.md)；结合该页锁定的源码入口静态核查，未安装执行。
- **标题：** Ponytail
- **类型：** repo
- **作者：** Dietrich Gebert
- **链接：** https://github.com/DietrichGebert/ponytail
- **入库日期：** 2026-07-03
- **热度快照（2026-10-01）：** Trendshift 叙事约 **+32.7k stars/月**；GitHub API 约 **149.3k** stars
- **一句话说明：** 面向 20+ 编码代理 harness 的可安装技能/插件：用「懒但资深」的 **必要性阶梯（YAGNI → 复用 → stdlib → 原生 → 依赖 → 一行 → 最小实现）** 约束代理 **少写代码** 而非少做思考；宣称在真实 agentic 基准上平均约 **-54% LOC、-22% token、-20% cost、-27% time** ；安全测试通过率仅限所测用例（验证/错误处理/安全/无障碍不砍）。
- **为什么值得保留：** 与本站 [Karpathy LLM Wiki](../../wiki/concepts/llm-wiki-karpathy.md) + [schema/ingest](../../schema/ingest-workflow.md) 维护强相关：本仓库 ingest 会反复改脚本与派生文件，ponytail 针对 **过度工程化（装库写 wrapper）** 而非单纯 **输出措辞**；与 [Caveman](caveman.md)（压缩 mouth）、[Superpowers](obra-superpowers.md)（交付流程）形成 **代码量 / 措辞 / 流程** 三角对照；README 含可复现 agentic benchmark（FastAPI+React 模板、12 任务、n=4）。
- **沉淀到 wiki：** 是 → [`wiki/entities/ponytail.md`](../../wiki/entities/ponytail.md)

## README 要点（归纳）

- **定位叙事：** 「长马尾资深工程师」— 你给他五十行，他换成一行；ponytail 把该品味写进代理默认行为。
- **核心机制 — 必要性阶梯（写代码前停在上层即可）：**
  1. 这功能需要存在吗？→ YAGNI 跳过
  2. 代码库里已有？→ 复用
  3. 标准库能做？→ 用 stdlib
  4. 平台原生能力？→ 用原生（如 `<input type="date">`）
  5. 已装依赖？→ 用依赖
  6. 一行能写？→ 一行
  7. 最后才写「能工作的最小实现」
- **安全红线：** 信任边界校验、数据丢失处理、安全、无障碍 **永不削减**；与裸「YAGNI + one-liners」提示词对照时后者 safety 约 95%。
- **强度档位：** `lite` / `full`（默认）/ `ultra` / `off`；`PONYTAIL_DEFAULT_MODE` 或 `~/.config/ponytail/config.json`。
- **命令族：** `/ponytail`、`/ponytail-review`（diff 过度工程审查）、`/ponytail-audit`（全仓）、`/ponytail-debt`（延后 shortcut 台账）、`/ponytail-gain`（基准成绩板）、`/ponytail-help`。
- **多 harness：** Claude Code / Codex / Copilot CLI / Pi / OpenCode / Gemini / Antigravity / Hermes / Devin / OpenClaw / Swival / CodeWhale 等；Cursor/Windsurf/Cline/Aider/Kiro/Zed 等 **复制规则文件**（`.cursor/rules/`、`AGENTS.md` 等），见 `docs/agent-portability.md`。
- **生命周期 hook：** Claude Code / Codex 等用 Node.js hook 每轮注入规则；需 `node` 在 PATH。
- **基准（agentic，2026-06-18）：** headless Claude Code 编辑 [full-stack-fastapi-template](https://github.com/fastapi/full-stack-fastapi-template)，12 feature tickets，Haiku 4.5，n=4；对照无 skill、caveman、裸 YAGNI prompt。ponytail 唯一 **全指标下降且 100% safe**；date picker 等 over-build 陷阱降幅最大（404→23 行），已极简代码接近 0%。详见 `benchmarks/results/2026-06-18-agentic.md`。
- **协议：** MIT。

## 对 wiki 的映射

| 主题 | 目标页面 |
|------|----------|
| 实体页（主） | [`wiki/entities/ponytail.md`](../../wiki/entities/ponytail.md) |
| 输出压缩对照 | [`wiki/entities/caveman.md`](../../wiki/entities/caveman.md) |
| 交付流程对照 | [`wiki/entities/superpowers-obra.md`](../../wiki/entities/superpowers-obra.md) |
| 轻量技能对照 | [`wiki/entities/mattpocock-skills.md`](../../wiki/entities/mattpocock-skills.md) |
| LLM Wiki 范式 | [`wiki/concepts/llm-wiki-karpathy.md`](../../wiki/concepts/llm-wiki-karpathy.md) |

## 与本站 sources 的其它锚点

- 输出 token 压缩：[caveman.md](caveman.md)（ponytail 基准对照臂之一）
- 流程方法论：[obra-superpowers.md](obra-superpowers.md)
- 日常工程技能：[mattpocock-skills.md](mattpocock-skills.md)

## 固定版本的一手资料复核（2026-12-07）

v5.3 README 的 v5 基准用 Claude Code + Opus 5.5 在 39 个任务上各重复五次，v5 的代码行数、输出 token、费用、时间分别为无技能基线的 47%、55%、74%、59%；六个安全测试场景的 30 次通过不能外推为通用安全保证。
