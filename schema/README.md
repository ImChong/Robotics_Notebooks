# Schema 目录说明

本目录存放知识库的**维护规则与机器可读数据**，不是面向读者的 wiki 正文。维护前建议先读 [ingest-workflow.md](ingest-workflow.md)。

## 文件索引

| 文件 | 用途 |
|------|------|
| [ingest-workflow.md](ingest-workflow.md) | Ingest / Query / Lint / Index 等日常操作步骤与约定 |
| [content-directories.md](content-directories.md) | `wiki/`、`sources/`、`references/` 等根目录如何选用 |
| [linking.md](linking.md) | 内链相对路径写法与关联区块建议 |
| [naming.md](naming.md) | 文件与目录命名约定 |
| [page-types.md](page-types.md) | Wiki 页面类型与 frontmatter 字段 |
| [log-format.md](log-format.md) | `log.md` 叙事条目格式（站点活动以 git 为准） |
| [canonical-facts.json](canonical-facts.json) | `lint_wiki.py` 矛盾检测用的事实规则数据 |
| [institutions.json](institutions.json) | 研究机构/公司规范名称与 tag 别名注册表（`中文（English）`） |
| [topics.json](topics.json) | 知识图谱 17 个固定社区主题定义 |
| [unavailable-resources.json](unavailable-resources.json) | 详情正文首行跳过的已复核失效地址，保留文末引用 |
| [page-aliases.json](page-aliases.json) | 已合并或更名页面的旧 ID → canonical ID 重定向映射 |
| [abbrev-glossary.json](abbrev-glossary.json) | 英文缩写权威词典与规范大小写别名 |
| [search-regression-cases.json](search-regression-cases.json) | 搜索质量回归测试用例数据 |
| [paper-notebook-index.json](paper-notebook-index.json) | Robot Learning Paper Notebooks 论文笔记 URL 索引（由脚本同步） |
| [paper-notebook-wiki-overrides.yml](paper-notebook-wiki-overrides.yml) | 论文笔记 → 本库 wiki 路径的手动映射 |
| [paper-notebook-wiki-map.yml](paper-notebook-wiki-map.yml) | 合并后的完整映射（手动 + 自动，供脚本读取） |
| [paper-notebook-wiki-full-map.yml](paper-notebook-wiki-full-map.yml) | 论文笔记 → wiki 完整映射（含分类 bootstrap 生成的实体页） |
| [paper-notebook-wiki-auto-map.yml](paper-notebook-wiki-auto-map.yml) | 脚本自动匹配生成的论文笔记 → wiki 映射快照 |
| [paper-notebook-categories.json](paper-notebook-categories.json) | Paper Notebooks 14 类主页分类元数据 |
| [rl-sim2sim-demo-index.json](rl-sim2sim-demo-index.json) | RL Sim2Sim Demo 站点与三条 G1 策略索引 |
| [rl-sim2sim-demo-wiki-map.yml](rl-sim2sim-demo-wiki-map.yml) | Sim2Sim 演示 → 本库 wiki 路径映射 |

## 与其它文档的关系

- 提交与 CI 命令：[../docs/contributing-ci.md](../docs/contributing-ci.md)
- 贡献总入口：[../CONTRIBUTING.md](../CONTRIBUTING.md)
- 自动化维护者说明：[../AGENTS.md](../AGENTS.md)
- 合并前 GitHub Actions 门禁（非 schema 正文）：[../docs/checklists/github-actions-ci-gate.md](../docs/checklists/github-actions-ci-gate.md)
