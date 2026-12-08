# LearnPrompt（LearnPrompt/LearnPrompt）

> 来源归档

- **标题：** LearnPrompt — 永久免费开源的中文 AI 实战教程
- **类型：** repo / course
- **作者：** Carl（卡尔）/ 卡尔的 AI 沃茨 / GoodCase.ai
- **链接：** https://github.com/LearnPrompt/LearnPrompt
- **官网：** https://www.learnprompt.pro
- **Stars：** ~2643（2026-09-20）
- **入库日期：** 2026-09-20
- **一句话说明：** GitHub 组织默认 Profile README 兼新版 AI Practice Wiki 项目仓：从早期 AIGC 工具课升级为 **真实任务驱动** 的中文教程（Claude Code、Codex、Agent Harness、Skills、Loop、Obsidian、Hermes/OpenClaw），并索引鲁班/庖丁/蔡伦等 **班门家族** skills 与 Carl Skills 工作流仓。
- **为什么值得保留：** 与本站 [Karpathy LLM Wiki 模式](../../wiki/concepts/llm-wiki-karpathy.md) 及 [ingest 规范](../../schema/ingest-workflow.md) 同向 — 强调 **任务卡、验收、把踩坑写进规则/Skill**；中文路径覆盖本库维护者常用的 Cloud Agent / skills 生态；OpenClaw/Hermes 教程可补 [openclaw 实体页](../../wiki/entities/openclaw.md) 文档侧链。
- **沉淀到 wiki：** 是 → [`wiki/entities/learnprompt.md`](../../wiki/entities/learnprompt.md)
- **核对范围：** 2026-12-07，README 的学习资料定位、试验方向、历史保留和参考入口，以及编排状态机示例。
- **通读：** 已完成

## 开源状态

**已开源**：主仓 README + 教程站源码；站点部署于 learnprompt.pro。License 字段 GitHub API 为 `NOASSERTION`，以仓库 `LICENSE` 文件为准（README 声明永久免费开源）。

## README 要点（归纳，2026-09-20）

- **定位演变：** 两年前解决 Prompt / ChatGPT / Midjourney / SD / Runway 入门；2026 升级为 **AI native 教程** — 少工具目录、多真实任务（研究、写稿、PPT、改代码、知识库、Agent 工作台）。
- **维护愿景：** 让 LearnPrompt 本身成为 **被 AI 工作流持续维护** 的项目 — wiki skills 拆主题、更新过期内容、沉淀实测流程。
- **核心叙事：** *Idea → Task → Delivery → Memory*；Agent 交回代码后看 diff、跑测试；做完把坑记到项目规则或 Skill。
- **代表子项目（README 索引）：**
  - **教程：** LearnPrompt 主站（47 篇 / 8 路径）
  - **信息：** [ai-news-radar](https://github.com/LearnPrompt/ai-news-radar)
  - **Skill 打磨：** [luban-skill](https://github.com/LearnPrompt/luban-skill)（skills.sh 分发）
  - **PPT：** [humanize-ppt](https://github.com/LearnPrompt/humanize-ppt)
  - **观测：** [skillrush-town](https://github.com/LearnPrompt/skillrush-town)
  - **班门家族：** luban / paoding / cailun / afu / loop-engineering（愚公）/ partner（搭子）/ irasutoya 配图 / cc-harness-skills
  - **方法论 skills：** [andrej-karpathy-skills](https://github.com/LearnPrompt/andrej-karpathy-skills)
  - **工作流仓：** [carl-skills](https://github.com/LearnPrompt/carl-skills)
- **参考致谢：** [Learn Prompting](https://learnprompting.org/zh-Hans/)、khazix-skills、alchaincyf、guizang-ppt-skill 等。

## 与本站 sources / wiki 的锚点

| 关联 | 说明 |
|------|------|
| [learnprompt-pro.md](../sites/learnprompt-pro.md) | 教程站结构与 8 路径索引 |
| [llm-wiki-karpathy.md](../../wiki/concepts/llm-wiki-karpathy.md) | 知识编译 + Agent 记忆同构 |
| [openclaw.md](../../wiki/entities/openclaw.md) | 站点含 OpenClaw 架构导读 |
| [hermes-agent.md](../../wiki/entities/hermes-agent.md) | Hermes 学习循环教程 |
| [mattpocock-skills.md](../../wiki/entities/mattpocock-skills.md) | 工程 skills 轻量对照 |
| [nuwa-skill.md](../../wiki/entities/nuwa-skill.md) | 人物/方法论 skill 蒸馏对照 |
| [andrej-karpathy.md](../../wiki/entities/andrej-karpathy.md) | 上游 andrej-karpathy-skills 人物源 |

## 本批核对

新版首页将教学内容、实验和具名技能分开。状态机例子以统一验收与重试预算区分正常收敛和人工接手。

- [LearnPrompt/LearnPrompt，提交 33db714b](https://github.com/LearnPrompt/LearnPrompt/tree/33db714b1713e50e3a831b51d7f47fd4978a4a31)
- [README.md](https://github.com/LearnPrompt/LearnPrompt/blob/33db714b1713e50e3a831b51d7f47fd4978a4a31/README.md)
