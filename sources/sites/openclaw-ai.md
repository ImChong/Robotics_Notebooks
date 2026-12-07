# OpenClaw 官网

> 来源归档

- **标题：** OpenClaw — Personal AI Assistant
- **类型：** site / product
- **链接：** <https://openclaw.ai/>
- **代码：** <https://github.com/openclaw/openclaw>
- **安装：** `curl -fsSL https://openclaw.ai/install.sh | bash`
- **入库日期：** 2026-08-04
- **核对范围：** https://openclaw.ai/（HTML 及官方 Markdown 镜像 https://openclaw.ai/index.md 全文）
- **通读：** 已完成
- **一句话说明：** OpenClaw 官方入口：跨 macOS/Linux/Windows 的开源个人 AI 助手 / agent harness；技能目录与消息通道生态。
- **沉淀到 wiki：** [`wiki/entities/openclaw.md`](../../wiki/entities/openclaw.md)

## 开源状态（步骤 2.5）

- **代码：** [openclaw/openclaw](https://github.com/openclaw/openclaw) 公开；站点提供 Windows/macOS/Linux 桌面应用、iOS/Android 移动伴侣端及一键安装脚本（`install.sh` / `install.ps1`）。
- **结论：** **已开源**（仓库根目录 `LICENSE` 为 **MIT License**，Copyright (c) 2026 OpenClaw Foundation；无付费档、托管订阅或闭源企业版）。

## 核心摘录（官网核对）

- **产品定位：** 本地优先（local-first）开源个人 AI 助手，直接运行在用户 macOS、Windows 或 Linux 设备上，操作本地文件、浏览器与工具，同时可连接移动端与多类聊天应用（WhatsApp、Telegram、Discord、Slack、iMessage、Signal 等）。
- **模型与费用：** 支持云端托管模型（如 Claude、GPT）与本地模型；OpenClaw 本身免费开源，模型调用费用由用户与所选模型提供方直接结算；状态、记忆与凭证默认保留在运行 OpenClaw 的本机上。
- **社区与治理：** 由美国 501(c)(3) 非营利组织 **OpenClaw Foundation** 独立托管与签署发布，核心团队全职维护；捐赠方与基础设施赞助方不控制项目方向；默认开启每日版本检查（可通过 `update.checkOnStart: false` 关闭）。

## 对本库的意义

- 四足/具身课程中作为 **语音/自然语言控制平面** 部署入口。
- [Philia](../../wiki/entities/philia.md) 在其上扩展 Robot Gateway；技能生态见 [SenseNova-Skills](../../wiki/entities/sensenova-skills.md)、[Hermes Agent](../../wiki/entities/hermes-agent.md)。
