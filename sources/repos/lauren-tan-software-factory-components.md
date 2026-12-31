# Lauren Tan 软件交付工作流相关公开组件（七个入口）

- **类型：** repo 来源索引 / 独立组件组合，不是单一开源产品
- **作者归属：** Lauren Tan（poteto）个人工具与 Cursor pstack；另有 Microsoft Playwright、Antithesis Bombadil 独立上游
- **核对日期：** 2026-12-31
- **核对范围：** 七份仓库 README 完整读取及固定提交 blob SHA 一致性核对；通读 Noodle 安装、入门、介绍、Skills、Scheduling；How 主技能；verification-skill-example 主技能、功能索引；brainmaxxing README、CLAUDE.md 与 hooks 配置；pstack README、入口技能、autopilot-full、shipping、eval、Guide 的 overnight 与 make-it-yours 章节；核对 Playwright 测试记录选项、Bombadil 官方示例入口。并未逐文件审核全部七套源码、安装运行或接入商业平台。
- **通读：** 已完成
- **开放状态：** 七个入口都能公开阅读，有独立许可证/适用范围；没有定位 Grok Bot / Dune 完整生产配置和内部业务源码，不宣称可一键复现实际团队。
- **wiki 映射：** [Coding Agent 信任金字塔](../../wiki/concepts/agentic-coding-trust-pyramid.md)

| 组件与固定版本 | 许可（当前快照） | 作用与实际入口 |
| --- | --- | --- |
| [poteto/noodle](https://github.com/poteto/noodle/tree/82d2921c52370f23f29086de81ccfb600939c037) | MIT | Go 编排器，`noodle start`；[入门](https://github.com/poteto/noodle/blob/82d2921c52370f23f29086de81ccfb600939c037/docs/getting-started.md)、[调度](https://github.com/poteto/noodle/blob/82d2921c52370f23f29086de81ccfb600939c037/docs/concepts/scheduling.md)。 |
| [cursor/plugins/pstack](https://github.com/cursor/plugins/tree/6806285baa693aa11896f68bdb1b9d12d54ff779/pstack) | pstack 子目录 MIT（独立 LICENSE） | 角色模型配置、22 种 playbook、验证与交付；[夜间指南](https://github.com/cursor/plugins/blob/6806285baa693aa11896f68bdb1b9d12d54ff779/pstack/docs/guide/07-overnight.md)。 |
| [poteto/how](https://github.com/poteto/how/tree/b1ef42969ea7a2bb50aa26c2480274828a0385e7) | MIT | [SKILL.md](https://github.com/poteto/how/blob/b1ef42969ea7a2bb50aa26c2480274828a0385e7/skills/how/SKILL.md) 路由简单/复杂调查、解释/批评，复杂情况先分工探索再综合。 |
| [poteto/verification-skill-example](https://github.com/poteto/verification-skill-example/tree/d5abe70d0d8c671672b6cef4069363f26c488feb) | GitHub 许可字段为空 | 虚构 Atlas 的 [验证技能](https://github.com/poteto/verification-skill-example/blob/d5abe70d0d8c671672b6cef4069363f26c488feb/.cursor/skills/verify-atlas/SKILL.md) 和[功能地图](https://github.com/poteto/verification-skill-example/blob/d5abe70d0d8c671672b6cef4069363f26c488feb/.cursor/skills/verify-atlas/references/features/README.md)；刻意省略 control-atlas.mjs 驱动，不能直接运行。 |
| [microsoft/playwright](https://github.com/microsoft/playwright/tree/ee42e2ecf12d12503fb466411ff1288a73b0e1eb) | Apache-2.0 | 浏览器 E2E、断言、隔离、截图、视频、trace；[记录参数](https://playwright.dev/docs/test-use-options#recording-options)，默认录制关闭。 |
| [antithesishq/bombadil](https://github.com/antithesishq/bombadil/tree/7e3056c32f31b85a186230ad52d779778df79b29) | MIT | Web/终端 UI 属性测试；[官方示例](https://antithesishq.github.io/bombadil/browser/3.7-examples.html)，随机探索给定属性和动作生成器，而非仅执行固定用户轨迹。 |
| [poteto/brainmaxxing](https://github.com/poteto/brainmaxxing/tree/ec4d8e43dee639d6f5d94aed3ca16af7b298ecfc) | MIT | Claude Code 的 Markdown/Obsidian 记忆库；`reflect`、`ruminate`、`meditate` 等技能；SessionStart 注入索引，PostToolUse 触发重索引（[配置](https://github.com/poteto/brainmaxxing/blob/ec4d8e43dee639d6f5d94aed3ca16af7b298ecfc/.claude/settings.json)）。 |

## 接口与可复用的流程

- Noodle 将 backlog、活跃代理、容量、历史、可调度技能写成 `.noodle/mise.json`；调度代理写 `.noodle/orders-next.json`，框架验证后提升为 orders.json，再在独立 worktree 派发阶段。相同 group 可并行，下一组等待当前组完成；合并串行；入门文档区分 auto 自动合入与 supervised/manual 留待复核。调度条件是自然语言，不是确定性 CI 断言。
- pstack 的 `/setup-pstack` 配置角色模型，`/poteto-mode` 按任务匹配 playbook。夜间运行要有可验收终止条件、隔离版本、决策记录和停止条件。autopilot-stack 只交付已验证 PR；autopilot-full 才在授权范围内合并。独立 verifier 要验证实际产物；每个新 head 仍需绿灯，语义变化要新验证，不能把 README 的宽松示例当成跳过强制门禁的权限。
- 功能地图定义相关用户路径、成功/失败/取消/空状态、持久化及可观测副作用。Playwright 证据可重放但仅覆盖走过的路径；Bombadil 用属性和动作生成拓宽搜索，二者不自动证明所有行为。
- brainmaxxing 提供跨会话知识的可维护索引，记忆可能过期、矛盾或敏感。不要把历史对话无筛选上传服务或提交仓库。对技能改动使用同任务/模型配对盲评，必要时消融及负对照；有实际验证收益再保留。
- 这七个项目的接口和依赖各自独立，没有统一的 Matcha/Grok Bot 生产部署清单。其可组合性是编辑者归纳，不是已完成的集成实验。

