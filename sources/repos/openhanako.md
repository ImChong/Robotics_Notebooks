# HanaAgent（liliMozi/openhanako）· 官方源码

- **仓库：** [liliMozi/openhanako](https://github.com/liliMozi/openhanako)；README 品牌名为 HanaAgent，仓库和 Releases 仍使用旧 URL。
- **作者 / 归属：** [liliMozi](https://github.com/liliMozi) 的个人项目；官网声明不隶属于任何公司。
- **许可与分发：** Apache-2.0；[官方 Releases](https://github.com/liliMozi/openhanako/releases) 提供安装包；[官网归档](../sites/openhanako.md)。
- **核对范围：** 2026-12-01 通读固定提交 [中文 README](https://github.com/liliMozi/openhanako/blob/9a6cabf8c513db5edc6cf8179a538c9075885c6e/README.md)，复核服务端 chat、会话提交、Agent 初始化与记忆 ticker、Hub 调度及许可；没有安装或运行客户端。
- **通读：** 已完成

## 可追踪入口

以下路径均为核对提交 `9a6cabf8c513db5edc6cf8179a538c9075885c6e`：

- [server/routes/chat.ts](https://github.com/liliMozi/openhanako/blob/9a6cabf8c513db5edc6cf8179a538c9075885c6e/server/routes/chat.ts) 将会话提交函数注入聊天路由。
- [core/desktop-session-submit.ts](https://github.com/liliMozi/openhanako/blob/9a6cabf8c513db5edc6cf8179a538c9075885c6e/core/desktop-session-submit.ts) 解析会话，构造模型输入，订阅文本增量和工具事件，再调用 `engine.promptSession`。
- [core/agent.ts](https://github.com/liliMozi/openhanako/blob/9a6cabf8c513db5edc6cf8179a538c9075885c6e/core/agent.ts) 初始化事实库与摘要管理器，在记忆模型配置可用时建立 ticker；[hub/scheduler.ts](https://github.com/liliMozi/openhanako/blob/9a6cabf8c513db5edc6cf8179a538c9075885c6e/hub/scheduler.ts) 处理后台触发与完成通知。
