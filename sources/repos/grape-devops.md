# Grape — AI Native DevOps

- **类型：** 开源组织级 DevOps 编排平台
- **仓库：** <https://github.com/grape-dev/grape>
- **项目主页：** <https://www.grapedev.cn/>
- **维护者：** Grape contributors（LICENSE 署名）
- **版本：** [1b4eb5ed2a485272665b1ce90c6b357ea2f6fbdd](https://github.com/grape-dev/grape/tree/1b4eb5ed2a485272665b1ce90c6b357ea2f6fbdd)，提交日期 2026-12-24
- **许可证：** MIT；外部执行引擎、模型、云平台的许可及费用另行核对。
- **核验日期：** 2026-12-26
- **通读：** 已完成
- **核对范围：** 官网公开介绍的主要架构、场景和接入部分；固定版本英文 README 全文、中文 README 主要功能及指标段、LICENSE、安全政策、SETUP.AGENT 全文、文档导航、配置与部署文档主要段落、用户手册的概览、Agent、流水线、快速上手、运行时、技能及知识库章节；核查全量 Git 文件树（8,629 个跟踪文件）、Webhook 接收与持久化、消费、流水线派发、引擎选择、知识演进与治理核心实现及 QA 技能契约。未逐文件通读全部历史 docs/、tests/、所有 8,629 个文件和第三方链接；未启动生产服务、注册账号、托管真实仓库或实际调用付费引擎。
- **源码状态：** 已开源，包含服务端、前端、执行引擎适配、Worker、CLI 契约、部署配置和测试；官网托管服务与外部模型服务不等于本仓源码。
- **知识节点：** [Grape](../../wiki/entities/grape-devops.md)

## 原始入口

- [官方项目介绍](https://www.grapedev.cn/) — 五阶段角色、托管与自部署、场景与知识库。
- [README](https://github.com/grape-dev/grape/blob/1b4eb5ed2a485272665b1ce90c6b357ea2f6fbdd/README.md)、[中文 README](https://github.com/grape-dev/grape/blob/1b4eb5ed2a485272665b1ce90c6b357ea2f6fbdd/README.zh.md) — 系统目标与作者组织统计。
- [配置](https://github.com/grape-dev/grape/blob/1b4eb5ed2a485272665b1ce90c6b357ea2f6fbdd/docs/CONFIGURATION.md)、[部署](https://github.com/grape-dev/grape/blob/1b4eb5ed2a485272665b1ce90c6b357ea2f6fbdd/docs/DEPLOYMENT.md)、[流水线](https://github.com/grape-dev/grape/blob/1b4eb5ed2a485272665b1ce90c6b357ea2f6fbdd/help/usage/pipeline.md)、[运行时](https://github.com/grape-dev/grape/blob/1b4eb5ed2a485272665b1ce90c6b357ea2f6fbdd/help/usage/runtimes.md)
- [Webhook 接收](https://github.com/grape-dev/grape/blob/1b4eb5ed2a485272665b1ce90c6b357ea2f6fbdd/src/domains/runtime/routes/webhook.py)、[持久化 inbox](https://github.com/grape-dev/grape/blob/1b4eb5ed2a485272665b1ce90c6b357ea2f6fbdd/src/domains/runtime/webhook_inbox.py)、[事件流水线](https://github.com/grape-dev/grape/blob/1b4eb5ed2a485272665b1ce90c6b357ea2f6fbdd/src/domains/runtime/pipeline/event_pipeline.py)、[节点派发](https://github.com/grape-dev/grape/blob/1b4eb5ed2a485272665b1ce90c6b357ea2f6fbdd/src/api/pipeline_executor.py)
- [A2A 派发](https://github.com/grape-dev/grape/blob/1b4eb5ed2a485272665b1ce90c6b357ea2f6fbdd/src/domains/runtime/a2a_dispatch.py)、[知识演进](https://github.com/grape-dev/grape/blob/1b4eb5ed2a485272665b1ce90c6b357ea2f6fbdd/src/domains/grape_context/orchestration/evolution.py)、[QA 技能](https://github.com/grape-dev/grape/blob/1b4eb5ed2a485272665b1ce90c6b357ea2f6fbdd/.grape/skills/qa/code-quality/qa-cli/SKILL.md)

## 证据边界

README 的指标是作者生产统计，日均任务 901→3,072，活跃人均日任务 9.4→39.4，日需求 98→733，任务失败率 9.1%→8.0%；QA 与 VOD 分别占 33% 和 26%，Coding 约 12%，8,386 测试用例和 90.3% 任务完成率不是受控实验、上线成功率或代码质量证明。官网有广播择优输出宣传，但已读 emit 路径是标签池首个符合条件的引擎认领；serial/parallel 的等待对象是派发入队结果，不能据此断言等待所有 Agent 的最终产物。操作手册明确 QA 后等待维护者合并；不同场景可跳过节点。README 列出三项生产前证据待补（迁移回滚演练、密钥轮换可观测性、共享部署实库演练）。技能数 README 的 15+ 与用户手册 60+ 口径不一致；本次仅数到 .grape/skills 下 27 个 SKILL.md，不推断市场总数。

静态验证：src 下 1,281 个 Python 文件 AST 解析均通过；隔离抽取原 delivery_id_from 函数做 3 项断言（显式投递头、缺失时 body 哈希、128 字符截断）均通过。未执行 webhook、DB、模型或完整端到端流程。
