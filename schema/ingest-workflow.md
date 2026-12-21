# Wiki Operations

> 本文件定义 Robotics_Notebooks 知识库的日常维护操作规范。
> 基于 Karpathy LLM Wiki 模式：LLM 是维护者，人类是 curator。
> 四种核心 ops：Ingest（吃进）、Query（查询）、Lint（体检）、Index（索引）。

维护者入口：**[schema 目录索引](README.md)**（本目录各规范与数据文件一览）。

---

## Op 1：Ingest — 新资料进入知识库

### 触发条件

满足以下任一条时，执行 ingest：
- 读了一篇值得留存的论文 / 博客 / 教程
- 看了有价值的视频或课程笔记
- 发现了新的工具、仓库、数据集
- 对某个概念有了新的理解或修正

### 步骤 1：判断资料类型

- `paper` — 论文
- `blog` — 博客文章
- `course` — 课程 / 教程
- `video` — 视频
- `repo` — 代码仓库
- `personal` — 个人理解 / 总结

### 步骤 1.5：使用 `ingest_paper.py` 快速生成模板

对于论文类资料，优先使用工具生成 sources/papers/ 模板，避免手动格式出错：

```bash
# 生成模板（填写后手动编辑论文摘录）
make ingest NAME=my_topic TITLE="论文集合标题" DESC="一句话说明"

# 等价命令
python3 scripts/ingest_paper.py my_topic --title "..." --desc "..."
```

模板生成后，编辑文件填写核心论文摘录（至少 3 条），并在每条下方填写 `对 wiki 的映射`。

### 步骤 1.6：通读项目原文（必做）

获取并通读主要原文：论文项目读论文全文（含方法、实验、局限及理解方法所需附录）；其他项目读官方原始技术文档及相关核心资料。记录原文链接、版本与核对范围；摘要、项目宣传页和转载不能替代全文。无法获得或读完时如实记录，PR 保持草稿，不得声称完成。

核对结果用两处固定字段记录，图谱健康度「原文已读完」只认这两处，不解读自由文本：

- 原文归档（`sources/` 下）写 `- **核对范围：** …`（说明读了哪些），并有且只有一行 `- **通读：** 已完成` 或 `- **通读：** 未完成`；
- wiki 页 frontmatter 写 `original:`，列出该页的原文归档（论文项目指论文归档，其他项目指官方文档 / 源码归档；周报、综述等二手资料不列）。

每份 `original` 都是「已完成」才算读完。`lint_wiki.py` 校验 `original` 路径存在且归档字段合法（阻塞 CI）。

### 步骤 2：进入 `sources/`

原始资料先收录到 `sources/` 对应子目录（`papers/`、`repos/`、`sites/`、`blogs/`、`courses/`、`videos/`、`talks/`、`books/`、`datasets/`、`models/`、`notes/`、`patents/`、`personal/`、`raw/`），根目录仅保留 `README.md` 总索引，保留完整来源信息。

- **`sources/raw/` 单文件体积上限**：仅收录 `< 500 KB` 的轻量文本/截图/小附件；更大的 PDF 论文、模型权重或多媒体二进制资源**一律不入库**，在对应 `sources/` 归档中通过 URL / arXiv ID / DOI 引用原文。

若不确定应落在 `sources/`、`references/`、`resources/` 还是直接进 `wiki/`，先看 [内容目录怎么选](content-directories.md) 的决策漏斗。

建议记录：
- 标题、链接、类型
- 一句话说明
- 为什么值得保留
- 来源日期（如果知道）

### 步骤 2.5：项目页与源码开放核查（有项目页时必做）

论文、博客或仓库 ingest 时，若资料带有 **项目页**（`*.github.io`、机构 lab 页、`research.nvidia.com/labs/...` 等），**必须先打开项目页**核对源码与数据是否开放，再写 wiki 或 `sources/` 归档。

**核查清单：**

1. **项目页头部 / Footer / Code / Resources 区** — 查找 GitHub、Hugging Face、Zenodo、ModelScope 等链接。
2. **区分开放程度**（写入归档与 wiki，勿含糊带过）：
   - **已开源**：训练/推理/部署代码、权重或数据集至少一项可公开获取 → 在 `sources/sites/<项目>.md` 的元数据行写明 `- **代码：** <url>`（及数据集行，如有）；若仓库值得单独导航，另建 `sources/repos/<name>.md`。
   - **部分开源**：仅 Sim2Sim、checkpoint、数据处理脚本等子集 → 在 wiki「局限与风险」或「工程实践」中写明 **已发布 / 待发布** 边界（参考 [VisualMimic 实体页](../wiki/entities/paper-notebook-visualmimic.md) 的「开源状态」小节）。
   - **宣称将开源 / 未列链接**：项目页或论文写 "code will be released" 但尚无 URL → 写明「截至入库日项目页未列 GitHub」并标注入库日期，便于后续 lint 跟进。
   - **确认未开源**：无代码链接且论文未承诺 → 在 wiki 局限中一句点明，避免读者误以为可复现。
3. **交叉链接**：`sources/sites/` ↔ `sources/repos/` ↔ `sources/papers/` 三处元数据互指（项目页、论文、代码 URL 齐全时）；升格 wiki 后 `## 参考来源` 至少链到对应 `sources/sites/` 或 `sources/repos/`。
4. **勿仅凭论文 PDF 臆断**：Code  availability 以 **项目页实际链接** 为准；PDF 写 open-source 但页上无链时，按「宣称 / 待核实」处理。

> **为什么单独成步**：大量机器人论文的复现入口在项目页而非 arXiv；漏查会导致 wiki 误写「暂无代码」或漏收官方仓库，损害选型与复现判断。

#### 详情正文首行的相关链接

在对应 wiki 页的 frontmatter 中填写已打开并核对作者、项目名和版本的一手资料。以 OpenVLA 为例：

```yaml
project: https://openvla.github.io/
arxiv: "2406.09246"
code: https://github.com/openvla/openvla
weights: https://huggingface.co/openvla/openvla-7b
```

- 按需补充 [可选字段](page-types.md#yaml-frontmatter-规范)。arXiv 编号用字符串，多个编号用 `papers` 列表。无对应资源时省略字段，不猜仓库名，不填示例地址、占位仓库、第三方实现或综述引用。
- 运行 `make export` 后核对覆盖统计与详情页。站点会在小图谱下方的「正文」首行生成 **相关链接：** [项目主页](https://openvla.github.io/) · [arXiv](https://arxiv.org/abs/2406.09246) · [GitHub](https://github.com/openvla/openvla) · [模型权重](https://huggingface.co/openvla/openvla-7b)。链接标签跟随首页语言偏好，也可在详情地址追加 `&lang=en` 验证英文。不要再手写一行，文末「参考来源」、`sources` 与 `original` 仍需完整保留。
- 老节点优先沿用明确字段，缺项时才从实体导语、资料表或已通读且能唯一对应的原文归档提取。归属不明时省略。若复查确认官方地址返回 404，在 [失效入口清单](unavailable-resources.json) 中登记并更新检查日期。地址恢复后再移除。超时、限流或临时服务故障不加入清单，导出过程不联网。

### 步骤 3：判断是否沉淀到 `wiki/`

#### 一篇论文一个独立详情节点，同一研究成果不重复（CI 门禁）

创建页面前先检索论文标题、arXiv ID、DOI、`project_id`、官方项目地址及源码仓库。**每篇独立论文必须有自己唯一的 `wiki/entities/paper-*.md` 详情节点**；同篇论文的 PDF、HTML、不同版本、项目页和官方训练/推理/部署代码统一映射该论文节点，禁止重复创建同一论文的 `project-*`、`repo-*` 或策展占位页。一个项目包含多篇独立论文时，各篇分别建立详情节点并互相链接，不能仅以同页引用列表代替详情；非论文项目按项目身份维护唯一实体。原始材料分别保存在 `sources/papers/`、`sources/sites/`、`sources/repos/`。

- 新项目实体填写稳定的 `project_id: <小写英文-slug>`，并标注主论文 `arxiv:` / `papers:`、官方 `project:` 或 `code:` 等身份材料。项目页可使用 `paper:` 引用论文编号，但也会参与重复检查。
- 一篇论文只对应一个主身份（优先 arXiv ID，其次 DOI / 规范化标题），不同版本不另建节点；`papers: ["ID1", "ID2"]` 只能用于文献索引，**不能替代每篇独立论文的详情节点**。多篇论文共享源码或项目页时，使用各自稳定 `project_id`，并用真实 `code_scope` / `project_distinction` 说明差异，避免重复身份及内容。
- 相同缩写、不同论文或独立工具不自动合并。一个源码仓库承载不同论文时，以各自主论文编号区分；确为独立单仓模块时，新节点须写明不同的 `code_scope`（模块路径）及 `project_distinction`（独立维护理由），不能用这两个字段为同项目资源拆页找理由。
- 合并节点必须迁移内链、来源映射和公司路线 ID，并将旧详情页 ID 登记到 `schema/page-aliases.json`；保留独有方法、实验、运行流程与来源，不复制清单模板正文。
- `python3 scripts/check_project_nodes.py --base HEAD` 是本地快速检查；`make ci-preflight` 自动执行。GitHub **Wiki Lint** 相对 PR base / push before 检查新增实体，且全库重复身份、规范化论文编号和项目 URL 均为阻塞项。正文引用和 `sources/` 多份归档不计作节点身份。

检查依赖明确的主身份字段；维护者仍需核对没有编号或地址的同名材料，不能以 CI 通过代替语义判断。

只有满足以下至少一条，才升格进 `wiki/`：
- 能解释一个重要概念
- 能补全一个方法页
- 能帮助做选型对比
- 能影响学习路线或研究判断

### 步骤 4：判断放进哪个 wiki 子目录

| 资料性质 | 目标位置 |
|---------|---------|
| 形式化基础（数学/理论框架）| `wiki/formalizations/` |
| 核心概念/方法 | `wiki/concepts/` 或 `wiki/methods/` |
| 实体（工具/框架/硬件）| `wiki/entities/` |
| 任务方向 | `wiki/tasks/` |
| 对比分析 | `wiki/comparisons/` |
| 学习路线 | `roadmap/` |

#### 学习路线统一收敛至 `roadmap/`

- 所有面向读者的主学习路径、行业/岗位入门路线与专题纵深路线统一放在 **`roadmap/`**（不再拆到 `wiki/roadmaps/`；不再保留 `wiki/references/` 单文件子目录，方法论页归 `wiki/concepts/`，索引列表归根级 `references/`）。

### 步骤 5：更新相关页面

若资料有价值：
- 更新一个已有 wiki 页（补充 cross-reference、关联关系）
- 或新建一个 wiki 页

同时补充：
- **`机构标签`** — 论文/实体页须在 frontmatter `tags` 中写入 `schema/institutions.json` 已注册的机构 **alias**（如 `sjtu`、`nvidia`）；正文 **核心信息** 表或 `| 机构 |` 行写明中文全称。多机构联合论文写全；注册表无对应条目时可先略过，或追加注册表后再写 tag。可用 `python3 scripts/sync_institution_tags.py` 从 `| 机构 |` 表与 sources 机构行同步。
  - **新增机构注册时**：`label` 必须为 **`中文（English）`** 全角括号格式（如 `弗莱鑫机器人（Flexion Robotics）`），见 [naming.md § 研究机构命名](naming.md)。`make ci-preflight` **不跑** pytest；改 `institutions.json` 后须额外 `make test`，否则 GitHub Actions **Tests** job 会因 `test_institution_naming` 失败。
- **`英文缩写速查`** — 紧跟页面「一句话定义」之后，固定标题 `## 英文缩写速查`，三列表格（缩写 / 英文全称 / 简要说明）；至少 3 行，覆盖本页核心缩写。格式与编写要求见 [page-types.md](page-types.md)「新增页面最低质量标准」。
- **`## 结论`（`wiki/entities/paper-*.md` 必做）** — 升格论文实体页时，在评测相关小节之后增加 **结论**：1 句总判 + 3–7 条可操作要点（何为真影响指标、何为次要代价、部署读法）。格式见 [page-types.md](page-types.md)；示例见 [YAHMP](../wiki/entities/paper-yahmp.md)。**后续 ingest 的论文页一律不得省略**；历史页在大幅改写时补齐。
- `参考来源` — 必须标注本次 ingest 的原始资料（至少 1 条），格式：
  ```markdown
  ## 参考来源
  - [资料标题](../../sources/xxx.md)
  ```
- `关联页面` — 至少 2 个相关 wiki 页
- `推荐继续阅读` — 至少 1 个外部资源
- **源码开放状态（有项目页时）** — 在「工程实践」或「局限与风险」中写明项目页核查结论（见步骤 2.5）；已开源则链到 `sources/repos/` 与官方仓库
- **不要让 Wiki Lint 变红** — 新建页之前检索 frontmatter `arxiv:`，命中已有页（含 `paper-rcl-*` 索引）就升级该页；新页必须有至少一条 **wiki 内链** 指入；正文避免 [canonical-facts.json](canonical-facts.json) 的否定模式与页内术语出现在同一行。这三项会失败 GitHub **Wiki Lint**。细则见步骤 8 表格。本地大量「sources 比 wiki 新」在 Actions 上不检查。
- **源码运行时序图（所有项目实体节点且有可运行官方代码时必做）** — 步骤 2.5 判定为 **已开源**，或 **部分开源且仓库内存在可辨识的训练 / 推理 / 部署入口**（脚本、CLI、`train.py` / `eval.py`、README 运行步骤等）时，在项目实体页增加 `## 源码运行时序图` 节（建议放在「流程总览」或「核心原理」之后、「工程实践」之前）。用 ```mermaid 的 `sequenceDiagram` 描绘 **运行时** 模块交互（数据加载 → 训练 / 推理 → 仿真或真机 IO），先阅读相关源码和官方运行入口，节点与调用关系须对齐实际代码与 `sources/repos/` 中的入口，不得使用未经核实的通用模板；推荐 `autonumber`，并在图下用 1–2 句点明关键复现路径。若仅有占位 README、权重未发布或无可运行实现，仍保留该节或于「工程实践」表中写明 `源码运行时序图 | **不适用**（原因）`，勿静默省略。
- **Mermaid 项目流程图（每个新建或本次主要更新的项目实体节点必做）** — 依据已通读的原文，在项目实体 wiki 页中增加一节（如「流程总览」），用 ```mermaid 代码块绘制**一张主干流程图**：节点对应模块边界，边对应数据/监督信号流向；子细节可用文字分节或第二张图，避免单图过度拥挤。渲染侧以 GitHub / 站点 Mermaid 为准，避免使用非标准语法。
  - 生成后检查代码围栏是否为标准三反引号；不要使用 `~~~mermaid` 或遗留 `§§§mermaid` 这类模板占位符，否则本站会将图显示为普通正文。
  - **Mermaid CI 门禁**：`npm ci && npm run lint:mermaid` 全量检查 `wiki/`、`roadmap/`、`tech-map/`、`references/` 中的图（包括 `<details>` 内图表），与本站锁定同一 Mermaid 版本。保留字节点 ID（例如 `graph`）、未加引号的括号、无效时序语法、空图、未闭合围栏、非标准围栏与占位符都会阻塞 CI；报错定位到文件和围栏行号。节点 ID 使用普通标识符，含标点的标签使用双引号。
  - `make ci-preflight`、`make ci-test` 和 GitHub **Tests / Validate all published Mermaid diagrams** 均执行此门禁；单页调试可用 `node scripts/check_mermaid.cjs wiki/entities/<page>.md`。此检查验证围栏与语法；图表布局与可读性仍须在目标渲染器中验证。
- 必要时更新 `index.md`

### 步骤 5.5：核对并挂载至已有纵深路线（必查）

每次新 ingest（新建或主要更新 `wiki/` 页面后），须确认本次内容是否符合**已有纵深路线**（[`roadmap/README.md`](../roadmap/README.md) 中列出的 `roadmap/depth-*.md` 及专题入门路线）：

- **符合已有纵深路线时**：
  - 打开对应的 `roadmap/depth-*.md`（或相关 `roadmap/*.md`），定位最契合的 Stage（通常在「### 推荐读什么」或对应小节），以标准相对路径 `[页面标题](../wiki/...)` 挂载该页链接，并附一句简明定位说明（点明它在该 Stage 解决的问题或与前后节点的分工），保持该路线原有格式与风格。
  - 若与多条纵深路线直接相关，可分别挂载到对应路线最相关的 Stage；若仅为泛泛提及而非该路线主线学习/工程所需，不必硬塞。
  - 建议在对应 `wiki/` 页面的 `## 关联页面` 中反向链回该纵深路线（如 `[VLA 纵深路线](../../roadmap/depth-vla.md)`），方便双向导航。
- **没有匹配的已有纵深路线时**：
  - 确认无匹配即可，**不要**为了单次 ingest 强行新建纵深路线，也不要勉强挂入不相关的路线，直接进入下一步。

> **为什么需要这一步**：避免新入库的论文与方法只停留在 `wiki/` 孤岛中，确保已有纵深路线随新资料持续演进、读者顺着路线即可读到最新节点。

> **为什么要在 wiki 页面内标注来源**：git 记录文件变更时间线，`log.md` 可选记录操作意图，但页面本身也应能追溯知识来源，
> 这样读者不依赖 git / log.md 就能知道这个 wiki 页的知识是从哪里编译来的。

### 步骤 6：`catalog.md` 本地按需预览（不再随 Git 入库）

`catalog.md` 已移出 Git 跟踪并加入 `.gitignore`（线上由 `hubs.html` + `site-catalog-v1.json` 按需浏览，不再维护静态 `catalog.md` 提交）。本地如需离线预览全库目录可运行 `make catalog`，切勿在 PR 中提交它（`scripts/pr_derived_guard.py` 会拦截）。

### 步骤 7：运行导出脚本

如果新增或大幅修改了 wiki 页面，运行导出脚本同步到前端：

```bash
make export  # 等价于 python3 scripts/export_minimal.py
# 同时更新 exports/site-catalog-v1.json、docs/exports/page-content/、docs/search-index*.json、docs/sitemap.xml
```

### 步骤 7.5：批量 bump 交叉引用 wiki 的 `updated`（推荐）

更新 `sources/papers/*.md` 并改写其中 `wiki/...` 映射后，**先** bump 链到的 wiki 页日历日，再 **一次性 commit**，最后只跑 **一轮** `make ci-preflight`：

```bash
# 仅 bump 本次改动的 source 所链接的 wiki 页；省略参数则扫描全部 papers
python3 scripts/bump_wiki_updated_for_sources.py sources/papers/your_new_paper.md
# 或：make bump-wiki-from-sources
```

这可避免 lint「sources 比 wiki 新」在多轮 preflight 里反复失败（尤其 agent 在未 commit 时重试）。

### 步骤 8：健康检查

确认知识库健康状态：

```bash
make ci-preflight  # 推荐：重新生成（gitignore 的）派生文件 + lint + export 质量门（单次约 2–5 分钟）
# 仅快速体检、不改派生文件时：make lint
```

**提交前完整门禁**（与 GitHub Actions 对齐；`ci-preflight` 本身**不含** pytest / ruff / mypy）：

```bash
make ci-test       # 镜像 .github/workflows/tests.yml（含 pytest）
```

#### ingest 高发 CI 失败点

| 症状 / 触发场景 | 根因 | 本地修复 |
|----------------|------|----------|
| **Tests / pytest** 报 `institution ... label=...` | 新增 `schema/institutions.json` 时 `label` 非 `中文（English）`（纯英文或颠倒格式） | 按 [naming.md § 研究机构命名](naming.md) 改 `label`，再 `make test` |
| **Wiki Lint**「Guard bot-owned / deploy-generated files」失败 | PR 修改了 `catalog.md` / `log.md` 或提交了统计文件 | `make sync-main` 后 push（自动以 main 为准，`log.md` 新增条目转存为 `log.d/` 碎片） |
| PR 与 main **合并冲突** | 旧分支仍带派生文件改动，或与他人改了同一 wiki 页 | `make sync-main`；派生文件自动消解，只剩真实源文件冲突时按内容手工合并 |
| **Wiki Lint** 或 **Export Quality** 失败 | 只跑了 `make graph` / `make export` 之一，本地派生 JSON 不全 | 只跑一轮 `make ci-preflight`（派生文件不入库，无需 commit） |
| **pytest** `FileNotFoundError`（`link-graph.json` 等） | 全新环境未生成 gitignore 的站点 JSON | 先 `make export graph`，再 `make test` |
| lint「sources 比 wiki 新」反复失败 | 交叉改多个 wiki 后未 bump `updated` | 先 `make bump-wiki-from-sources`（或指定 source），再 **一轮** `make ci-preflight`。GitHub Actions 上此检查被跳过（`GITHUB_ACTIONS=true`），**不能**用它判断 PR 是否会红 |
| **Wiki Lint** `duplicate_arxiv` | 新建页的 frontmatter `arxiv:` 与已有页（常见是 `paper-rcl-*` 策展索引）重复。一篇论文只允许一个详情节点 | 建页前 `rg '^arxiv: "ID"' wiki`。已有索引页则**改那一页**，不要再新建；公司路线 `id` 用该页的 `path_to_id` |
| **Wiki Lint** 孤儿页 / `graph-stats` 孤儿节点 | 新 wiki 页没有任何 **wiki 内链** 指向它。`company-roadmaps.json` 和 `sources/` 不算入链 | 至少从一个已有 wiki 页链入（对照页、方法页或相关实体）。改完后 lint 会先跑 `generate_link_graph.py`，只改 JSON 不够 |
| **Wiki Lint** `contradictions` | 新页正文命中 [canonical-facts.json](canonical-facts.json) 的 `neg_claims`，而其他页命中 `pos_claims`。匹配是**整页**正则，`π₀.*无预训练` 会在同一行从「π₀.₆」跨到后面的「无预训练」 | 否定句换说法，避免术语和否定模式落在同一行（尤其 `summary`）。不确定时用该事实的 `terms` / `neg_claims` 对新页跑一次检索 |
| 首页「最新知识节点」缺本次新增页 | 当日 wiki/roadmap 未进 git（未 commit）或仅为维护改动 | 提交新建页后重跑 `make ci-preflight`；维护改动出现在「更新记录」的维护开关下 |
| 「更新记录」新增远少于实际建页 | 旧口径解析 `log.md` 路径（已废弃） | 现以 git `A` 为准；确认新建文件已 commit 且 `make ci-preflight` 已跑 |

> **维护者习惯**：wiki / sources / schema 改动后，默认顺序为 `make ci-preflight` →（若动过 `institutions.json`、脚本或 `tests/`）`make test` → **只 commit 源文件与 `log.d/` 碎片** → push。

### 步骤 8.5：汇报节点健康度（ingest PR 必做）

每个 ingest PR（新增 / 改写 wiki 页）的**目标是入库页、本次改动的 wiki 页及入库页的所有直接关联 wiki 页均达到 3/3，正文必须逐页汇报最终健康度**（0–3，判据见 `generate_link_graph.compute_health_score`：元数据 + 阅读骨架 + 原文通读，draft/stub 封顶）。

**直接关联页验收（每次 ingest 必做）：**

- 以本次入库的主 wiki 页为起点（多篇入库则逐篇），收集其 frontmatter `related` 和正文「关联页面」中指向 `wiki/` 的实际页面，以及步骤 5 本次建立或更新的直接关联 wiki 页；按真实文件路径去重。未改动的存量关联页也必须检查，不因其未进入 git diff 而豁免。仅检查一跳直接关系，不递归扩展到关联页的关联页；外部链接、来源归档、路线和索引不属于本条的关联 wiki 页范围。
- 先实测全部相关页面，凡低于 3/3 的页，须尽可能在同一 PR 内依据一手资料补齐缺项（包括必要的原文通读、阅读骨架和元数据），随后重跑；已经满分的页无需制造无意义的改动。不得删除有效关联、虚标通读或 status、编造内容来凑分。
- 确实无法达到 3/3 时，在 PR 正文对应页面的「缺项」列写清实际缺项、具体阻碍（例如原文链接失效或全文不可访问）及已尝试的核对/修复；不得仅写「历史页」「未修改」或笼统的「待补充」。无法实测时明确列出未验证页面及原因，不得填猜测分数；未验证不等于达标。主入库页原文未读完仍须遵守步骤 1.6 的草稿要求。

使用现有脚本实测，`--changed` 与显式路径分开运行：

```bash
python3 scripts/report_health.py --changed   # 本次变更页
python3 scripts/report_health.py wiki/entities/<关联页>.md wiki/methods/<关联页>.md  # 替换为全部直接关联页实际路径（含未改动页）
```

- 把两次输出的表格合并、去重后贴进 PR 正文「节点健康度」小节，保留脚本输出的真实分数；标明哪些是未改动的直接关联页（可在表格外注明），未满分行补充具体原因；没有关联 wiki 页时明确说明；
- 未到 3 分的页必须在「缺项」里说明原因（如原文无法获取），不得隐瞒或把 status 虚标为 complete；
- 汇报的分数以提交前最后一次运行结果为准，后续改页须重跑。
- **CI 强制**：Wiki Lint 会对本 PR 新增 / 改动 / 重命名的 wiki 页自行运行同一脚本（`report_health.py --check-pr-body`），比对正文表格。缺页、健康度单元格不是脚本输出的 `N/3`（如「预计 3/3」「未运行」）、分数与实测不符、未满分的行缺项列没写原因，都会失败；日志与 Step Summary 给出实测表格可直接粘贴，改 PR 正文会自动重跑。现有 CI 不自动扩展到未改动的关联页；其完整清单和实测结果仍是 ingest 必须提交的人工/agent 验收项，不能以 CI 通过代替。

### 步骤 9：记录日志到 `log.d/` 碎片（叙事，可选但推荐）

`log.md` 是 **运营叙事**（一次 ingest 的意图、开源结论、query 问答），**不是** 站点活动数据源。

首页「最新知识节点」、更新记录热力图、图谱「更新明度」均由 **git 历史**驱动（`wiki/` / `roadmap/` 的 `A`/`M`/`R`）。因此 **不必** 在日志里逐条列出全部新建页路径；漏写路径不会再导致首页少显示节点。

仍建议每次 ingest / query 记一条（`make log` / `append_log.py`），方便 LLM grep 近期意图。**PR 不直接改 `log.md`**：`make log` 在 `log.d/` 下新建唯一文件名的碎片，合入 main 后由 `export.yml` 自动并入 `log.md` 顶部（避免并行 PR 在 `log.md` 顶部冲突）：

```bash
make log OP=ingest DESC="sources/papers/xxx.md — 简述覆盖的 wiki 页面与开源结论"
# 等价于 python3 scripts/append_log.py ingest "sources/papers/xxx.md — 简述"
```

格式参考 `schema/log-format.md`。正文可点到关键页，但完整文件清单以 git 为准。

**首页「最新知识节点」**：静态站 `docs/index.html` 通过 `exports/home-stats.json` 中的 `latest_wiki_nodes` 渲染。数据由 `make graph`（`scripts/generate_link_graph.py`）从 git 首次加入日收集最近窗口内的 **新增** 节点；浅克隆时回退 `log.md`。统计文件不入库，Pages 部署时生成；本地预览前运行 `make ci-preflight` 或 `make export graph`。

---

## Op 2：Query — 针对知识库提问

### 触发条件

- 想了解某个概念但不想翻完所有原始资料
- 想找"哪个页面涉及 X 和 Y 的对比"
- 想确认"关于这个主题目前 wiki 里有什么"
- 主动发现了一个值得深挖的连接

### 标准流程

**Step 1：定位相关页面**

先读 `index.md` 和相关分类页，找到最接近的 2-4 个 wiki 页。

**Step 2：综合分析**

精读相关页面，提取：
- 各页的核心结论
- 它们的相同点和分歧点
- 是否有页面已经过时或相互矛盾

**Step 3：形成答案**

好的答案可以是：
- 一个 wiki comparison 页面（两个方法的系统对比）
- 一个新的概念页（把多个来源的洞见综合成一篇）
- 对已有页面的补充（补充 cross-reference 或纠正矛盾）

**Step 4：判断是否写回 wiki**

写回标准：有独立的认知价值——不是简单的复述，而是有新的连接、对比或洞见。

**Step 5：写回到 wiki**

- 独立洞见（跨多个 wiki 页面的综合分析）→ 新建 `wiki/queries/xxx.md`，并在页面顶部注明触发问题
- 对比分析 → 新建 `wiki/comparisons/xxx.md`
- 新概念 → 新建 `wiki/concepts/xxx.md`
- 补充性内容 → 找到最接近的已有页面插入

写回页面格式要求（query 产物特有）：
```markdown
> **Query 产物**：本页由以下问题触发：「<问题一句话>」
> 综合来源：<列出精读的 wiki 页面>
```

**Step 6：记录日志（`make log OP=query ...` 写入 `log.d/` 碎片，勿直接改 `log.md`）**

```markdown
## [YYYY-MM-DD] query | <topic> | <问题一句话>

- Q: <问题摘要>
- A: <结论摘要>
- 写回：<写到哪个页面了，新页面还是已有页面>
- 涉及页面：<精读了哪些 wiki 页>
```

---

## Op 3：Lint — 定期健康检查

### 触发条件

- 每天早上定时任务自动跑（主要）
- 每隔一段时间（建议至少每 1-2 周一次）手动触发
- 新增大量页面后
- 发现某块内容明显过时或矛盾时

### 检查清单

1. **Orphan pages**：是否有页面没有任何 inbound link
2. **矛盾点**：新旧页面之间是否存在事实冲突
3. **缺失的 cross-reference**：某个概念被提到但没有自己的页面
4. **过时内容**：某页面长期未更新但相关来源已有新发展
5. **空壳页面**：只有标题没有实质内容的页面
6. **stale related**：某页面的 `related` 列表已经明显不反映当前知识结构
7. **索引一致性**：index.md 中的页面列表是否和实际 wiki 目录一致
8. **缺失英文缩写速查 / status / 实体出边（历史基线门禁）**：存量历史豁免清单冻结在 [`schema/lint-legacy-baseline.json`](lint-legacy-baseline.json)（只减不增）；所有**新增或未豁免页面**在 `make lint` / CI 中强制要求合法 `status:`（`stub` / `draft` / `complete`）、`## 英文缩写速查` 区块，以及 `entities/` 页面至少 2 个指向 `methods/` 或 `tasks/` 的关联出边（违例阻塞 CI）。

### Lint 后记录

```markdown
## [YYYY-MM-DD] lint | health-check | <简短描述>

- 发现：<问题 1>
- 发现：<问题 2>
- 修复：<问题 X 已修复>
- 待处理：<问题 Y 暂未处理，原因>
```

---

## Op 4：Catalog — 维护完整页面目录

### 触发条件

- 每次新增 wiki 页面后
- 每次删除或重命名 wiki 页面后
- 定期检查（建议配合 Lint 一起做）

### 维护原则

`index.md` 只保留核心导航与推荐阅读顺序；`catalog.md` 仅作为本地按需生成目录（已 `.gitignore`，不随版本库维护）。

更新内容：
- 本地按需运行 `make catalog`（`scripts/generate_page_catalog.py` 扫描 `wiki/`、`roadmap/`、`tech-map/` 与 `references/`）
- 不要将 `catalog.md` 提交入库
- 只有核心入口、推荐顺序或主线变化时才手工更新 `index.md`

---

## 操作符约定

| Op | 含义 |
|----|------|
| `ingest` | 新资料进入知识库 |
| `query` | 向知识库提问并将结果写回 |
| `lint` | 定期健康检查 |
| `catalog` | 重新生成 `catalog.md` 完整页面目录 |
| `structural` | 结构性变更（新增页面类型、路由调整等） |

---

## 与 `docs/change-log.md` 的分工

- **`log.md`** = 每次操作的时间线（ingest / query / lint / structural）
- **`docs/change-log.md`** = 重要结构性变更的里程碑记录（V1→V2、新入口/路由重大调整等）

日常维护优先写 `log.md`；里程碑性质的变化（如版本升级、重大架构调整）才写 `docs/change-log.md`。

---

## 注意事项

- 不要把 source 直接复制成 wiki — 要提炼，不是转存
- 不要把 wiki 页写成纯外链列表 — 要有知识归纳
- 不要为了收集而收集 — 优先服务学习与研究主线
- 不要在 ingest 时一次性做太多事 — 一次一条资料，深度到位再推进
- **有项目页必先查源码是否开放**（步骤 2.5），再写 wiki 开源表述与 `sources/repos/` 归档
- **每次 ingest 须检查入库页及全部直接关联 wiki 页健康度**（步骤 8.5）：目标均为 3/3，未满分须尽力修复并说明原因，未改动的关联页也须实测汇报。
- **每次新 ingest 须核对已有纵深路线**（步骤 5.5）：对照 [`roadmap/README.md`](../roadmap/README.md) 确认是否符合 `roadmap/depth-*.md` 内容，符合则挂载到对应 Stage，无匹配则略过
- 每次 ingest 用 `make log` 写一条 `log.d/` 碎片，不要遗漏；**不要**在 PR 里改 `catalog.md` / `log.md`
- 提交前务必 `make ci-preflight` 做本地检查（派生 JSON 不入库）
