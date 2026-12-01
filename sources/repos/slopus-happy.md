# Happy Engineering 官方仓库

- **原文：** https://github.com/slopus/happy/tree/9b126ccf59f5a4ef5e7be1e13c8cb1ce6a856211
- **核对范围：** 2026-12-01 通读固定提交的 README 和 PRIVACY.md，核对根 LICENSE、CLI 的 Codex 入口与会话加密代码。未登录模型帐号或实测跨设备同步。
- **通读：** 已完成
- **许可：** 主仓根 LICENSE 为 MIT；桌面应用与运行时是独立仓库，逐仓核对。
- **文档：** [官方文档](https://happy.engineering/welcome/)；[桌面端](https://github.com/slopus/happy-desktop)；[独立代理运行时](https://github.com/slopus/happy-agent)。

## 可确认的边界

主仓提供移动端、原 CLI、会话服务等源码；原 CLI 的主路径是 Claude Code 和 Codex。跨模型、多人会话按官方 README 应使用桌面端和 Happy Harness，不把整个产品能力套在原 CLI。会话内容的端到端加密与未加密的同步元数据、可关闭的使用分析、可选外部语音是不同数据路径。上游帐号和语音服务的用量或费用独立。

## 实现入口

- [Codex 命令](https://github.com/slopus/happy/blob/9b126ccf59f5a4ef5e7be1e13c8cb1ce6a856211/packages/happy-cli/src/commands/codexCommand.ts)：调用帐号与宿主初始化，再启动 daemon 和原 CLI Codex 适配。
- [会话运行](https://github.com/slopus/happy/blob/9b126ccf59f5a4ef5e7be1e13c8cb1ce6a856211/packages/happy-cli/src/codex/runCodex.ts) 与 [同步客户端](https://github.com/slopus/happy/blob/9b126ccf59f5a4ef5e7be1e13c8cb1ce6a856211/packages/happy-cli/src/api/apiSession.ts)：建立或复连会话，在客户端封装并同步消息。
- [隐私政策](https://github.com/slopus/happy/blob/9b126ccf59f5a4ef5e7be1e13c8cb1ce6a856211/PRIVACY.md)：区分会话内容、元数据、使用分析与语音上下文。

## 对 wiki 的映射

- [Happy 详情](../../wiki/entities/happy-agent-sync.md)
