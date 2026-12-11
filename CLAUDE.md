# CLAUDE.md

Behavioral guidelines to reduce common LLM coding mistakes. Merge with project-specific instructions as needed.

**Tradeoff:** These guidelines bias toward caution over speed. For trivial tasks, use judgment.

## 1. Think Before Coding

**Don't assume. Don't hide confusion. Surface tradeoffs.**

Before implementing:
- State your assumptions explicitly. If uncertain, ask.
- If multiple interpretations exist, present them - don't pick silently.
- If a simpler approach exists, say so. Push back when warranted.
- If something is unclear, stop. Name what's confusing. Ask.

## 2. Simplicity First

**Minimum code that solves the problem. Nothing speculative.**

- No features beyond what was asked.
- No abstractions for single-use code.
- No "flexibility" or "configurability" that wasn't requested.
- No error handling for impossible scenarios.
- If you write 200 lines and it could be 50, rewrite it.

Ask yourself: "Would a senior engineer say this is overcomplicated?" If yes, simplify.

## 3. Surgical Changes

**Touch only what you must. Clean up only your own mess.**

When editing existing code:
- Don't "improve" adjacent code, comments, or formatting.
- Don't refactor things that aren't broken.
- Match existing style, even if you'd do it differently.
- If you notice unrelated dead code, mention it - don't delete it.

When your changes create orphans:
- Remove imports/variables/functions that YOUR changes made unused.
- Don't remove pre-existing dead code unless asked.

The test: Every changed line should trace directly to the user's request.

## 4. Goal-Driven Execution

**Define success criteria. Loop until verified.**

Transform tasks into verifiable goals:
- "Add validation" → "Write tests for invalid inputs, then make them pass"
- "Fix the bug" → "Write a test that reproduces it, then make it pass"
- "Refactor X" → "Ensure tests pass before and after"

For multi-step tasks, state a brief plan:
```
1. [Step] → verify: [check]
2. [Step] → verify: [check]
3. [Step] → verify: [check]
```

Strong success criteria let you loop independently. Weak criteria ("make it work") require constant clarification.

---

**These guidelines are working if:** fewer unnecessary changes in diffs, fewer rewrites due to overcomplication, and clarifying questions come before implementation rather than after mistakes.

---

## 5. Claude Code Agent：PR 与验证截图

与 [Cursor Cloud Agent 流程](docs/checklists/cloud-agent-pr-workflow.md) 对齐：当本仓库由 **Claude Code Agent**（含 web / CLI / GitHub Action 任一形态）完成改动并推 PR 时，**默认应在 PR 正文中附验证截图**，证据级别按下表：

| 改动类型 | 默认必附 |
|----------|----------|
| 新增 / 改写 wiki 页面 | 该页面在静态站 `docs/detail.html?id=<page-id>` 上的渲染截图 |
| 新增 / 改写 roadmap 页面 | 对应 `docs/roadmap.html?id=...` 渲染截图（含 Mermaid 落稳） |
| 仅改 schema / 维护工具 / 脚本 | `make ci-preflight`（或等价门禁）输出截图即可 |
| 文档（如本文件本身）非渲染类改动 | 文字说明 + 命令输出即可，不强制截图 |

### 5.1 三步走（与 Cursor Cloud Agent 同流程）

1. **本地起静态服务**（仓库根目录）。站点大 JSON 与 sitemap 不入库（部署时生成），起服务前先生成一次（约 40 秒，纯标准库）：
   ```bash
   make export graph
   cd docs && python3 -m http.server 8765
   ```
2. **构造 detail-page-id 并截图**（推荐使用仓库脚本，自带 timeout + PNG 落盘判据）：
   ```bash
   ./scripts/screenshot_site_detail.sh wiki-entities-paper-behavior-foundation-model-humanoid
   # 自定义输出路径：
   ./scripts/screenshot_site_detail.sh wiki-entities-paper-... .cursor-artifacts/screenshots/bfm.png
   # 截局部（如 detail-sources 区块）：
   ./scripts/screenshot_site_detail.sh wiki-entities-paper-... out.png detail-sources
   ```
   - `<page-id>` 可在 `docs/sitemap.xml` 或 `docs/exports/site-catalog-v1.json` 的 `pages.detail_pages` 找到。
   - Cloud 环境没有 Chrome 时先 `sudo -n apt-get install -y -f` 装齐依赖，或按 [cloud-agent-pr-workflow.md §4.4](docs/checklists/cloud-agent-pr-workflow.md) 用 Playwright 兜底。
3. **嵌入 PR 描述**：在「验证截图」小节用 HTML 引用绝对路径，路径默认落 `.cursor-artifacts/screenshots/`（已被 `.gitignore` 屏蔽，不要提交进 git 历史）。
   ```html
   <img alt="BFM 详情页截图" src="/home/.../.cursor-artifacts/screenshots/bfm.png" />
   ```
   Cloud 环境会自动把绝对路径下的图片上传并重写为稳定 URL。

### 5.2 PR 正文最小骨架

```markdown
## 摘要
- <一句话改了什么 / 为什么>

## 验证
- `make ci-preflight` 通过（或：N/A，仅非 wiki 改动）
- 静态站详情页渲染正常

## 节点健康度（ingest / wiki 改动必填）
<`python3 scripts/report_health.py --changed` 与显式直接关联 wiki 页路径的实测表格（含未改动关联页）；未到 3 分须写具体缺项原因>

## 验证截图
<img alt="..." src=".cursor-artifacts/screenshots/<page>.png" />
```

**ingest PR 必须在正文汇报入库页、变更页及全部直接关联 wiki 页的健康度**（含未改动页）；目标均为 3/3，低分须尽力修复，无法满分须逐页说明原因（规范见 [ingest-workflow.md 步骤 8.5](schema/ingest-workflow.md)）。

### 5.3 与 AGENTS.md / cloud-agent-pr-workflow.md 的关系

- **流程主文档**：[docs/checklists/cloud-agent-pr-workflow.md](docs/checklists/cloud-agent-pr-workflow.md) — 分支、`ci-preflight`、截图脚本细节、Playwright 兜底等。
- **AGENTS.md** 内的「Cursor Cloud specific instructions」给出了同一指针；CLAUDE.md 这一节是 **Claude Code Agent 视角的对齐说明**，避免每次重新查阅。
- 中文 commit 规范（ingest / structural / fix 等格式）见 [AGENTS.md](AGENTS.md) §「Git 提交规范」。

### 5.4 避免合并冲突（agent 无需人工介入即可合入）

- **只提交源文件**：派生统计 / 导出 JSON 全部 gitignore，部署时生成；`make ci-preflight` 只做本地检查。
- **不改 `log.md`（`catalog.md` 已移出版本库）**：`log.md` 由 main 上的 `export.yml` 维护并按季度归档；本地可运行 `make catalog` 预览目录（`.gitignore` 已忽略），PR 禁止提交。日志用 `make log OP=... DESC="..."` 写入 `log.d/` 碎片。
- **006 起要求 `outro.refs`；015+ 共用 `episodes/common.js`**：零基础篇 `001`–`005` 与已冻结分镜不追改；新建 `ep015+` 复用 `media/zero-to-ppo-video/episodes/common.js`（不再复制 `00-common.js`），从 `006` 起严格遵守片尾一手资料 `outro.refs` 规范。
- **PR 与 main 冲突，或 Wiki Lint 的 guard 失败**：运行 `make sync-main` 后 push（派生文件自动以 main 为准，`log.md` 新增条目自动转存为碎片）。只剩真实源文件冲突时再按内容合并。

### 5.5 提交前格式化 Python（不靠 CI 兜底）

- 改动 `scripts/` 或 `tests/` 下的 Python 文件时，**每次 commit 前**运行 `python3 -m ruff format scripts tests && python3 -m ruff check scripts tests`，都通过再提交。
- 用 `python3 -m ruff`（`requirements-dev.txt` 装的版本，与 CI 一致），不要用 PATH 上可能过旧的 `ruff`：版本不同格式化结果不同，本地「通过」到 CI 仍会失败。
- CI 的 `ruff format --check` 只做兜底，不要依赖它发现格式问题。

---

## 6. 视频（`media/`）：一手资料核对与 Workbench 审核

- **观众完全零基础**：零基础篇的观众除了看过本系列前面几集，对其他相关知识（数学、编程、机器人）完全没有概念。做视频时，每个词、符号、公式、代码写法，要么前面几集讲过（说明第几集，并用一两句快速过一下怎么得到的，不能只说「第几集讲过 / 算过」就直接用结果），要么当场讲清楚，不默认观众会。细则见 [RELEASE_PLAN.md](media/zero-to-ppo-video/RELEASE_PLAN.md)「每集一个主题」。
- 做或改 `media/` 下的视频（零基础篇等）时，片中每个定义、术语、公式、数值，**除本仓库内容外，都要找官方一手资料核对**（教材原文、官方规范 / 文档、源码、原始论文；百科、博客只当线索），术语按一手资料的严格叫法。
- **借鉴的一手资料列在视频最末尾一页**（`outro.refs`），发布清单那一行写明。
- **014 起统一适配 `video-shotcraft` Workbench 工作流**：完成 `build.py` 与 `check_layout.mjs` 后，运行 `node media/zero-to-ppo-video/workbench.mjs <ep> --open` 生成 `out/<ep>/workbench/`（`out/` 已 gitignore，不要提交）并打开交互式 Workbench 供用户审核分镜与时间轴，再导出成片。工作清单见 [RELEASE_PLAN.md](media/zero-to-ppo-video/RELEASE_PLAN.md)「交付与审核：video-shotcraft 工作流」。
- 细则见 [media/zero-to-ppo-video/RELEASE_PLAN.md](media/zero-to-ppo-video/RELEASE_PLAN.md)「内容核对：一手资料」。起因：006 初版把绕固定轴的「固定角」叫成了欧拉角，观众指出后改正。
