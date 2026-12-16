# Mobius 官方仓库、科研团队文档与黑板源码

- **原文：** [官方 GitHub](https://github.com/mobius-system/mobius) · [官方文档](https://mobius-system.github.io/mobius/) · [中文 README](https://github.com/mobius-system/mobius/blob/5bb4325865a67948c79a1925b76da7e8ae403806/README.zh.md) · [组建智能体研究团队](https://github.com/mobius-system/mobius/blob/5bb4325865a67948c79a1925b76da7e8ae403806/docs/tutorial/20_research_agent_team.md)。
- **代码：** https://github.com/mobius-system/mobius
- **通读：** 已完成
- **核对范围：** 中文 README、科研团队教程与 LICENSE 全文；静态跟读科研黑板写入、异步投递与回写路径，以及自改项目的初始化脚本。未安装、未调用模型、未连接远程设备。
- **固定快照：** [5bb4325865a67948c79a1925b76da7e8ae403806](https://github.com/mobius-system/mobius/tree/5bb4325865a67948c79a1925b76da7e8ae403806)（2026-12-09）。
- **许可：** [Mobius Open Source License](https://github.com/mobius-system/mobius/blob/5bb4325865a67948c79a1925b76da7e8ae403806/LICENSE)，源码可阅，非商业使用受许可条款约束，商业使用须另获书面许可。
- **核查日期：** 2026-12-16（北京时间）。
- **对应节点：** [Mobius](../../wiki/entities/mobius-system-mobius.md)。

## 源码证据

- [科研路由](https://github.com/mobius-system/mobius/blob/5bb4325865a67948c79a1925b76da7e8ae403806/mobius/backend/routes/researches.ts#L652-L695)：用户与 CLI 分路鉴权、校验并写入。
- [黑板投递服务](https://github.com/mobius-system/mobius/blob/5bb4325865a67948c79a1925b76da7e8ae403806/mobius/backend/services/research-blackboard.ts#L234-L550)：追加记录后请求扫描，按有效会话分批调用相应后端，保存投递结果。
- [自改项目初始化脚本](https://github.com/mobius-system/mobius/blob/5bb4325865a67948c79a1925b76da7e8ae403806/mobius/scripts/bootstrap-self-evolve.js)：在满足条件时建立指向自身源码目录的项目。该脚本不是模型训练器，也不是变更自动验收的证据。
