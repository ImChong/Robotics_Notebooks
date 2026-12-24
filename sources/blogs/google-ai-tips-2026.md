# 70 of our most helpful tips and prompts of 2026 — Google 年度 AI 使用指南

- **类型：** blog
- **作者：** Molly McHugh-Johnson（Google The Keyword）
- **发布日期：** 2026-12-21
- **入库日期：** 2026-12-24
- **链接：** https://blog.google/innovation-and-ai/technology/ai/google-ai-tips-2026/
- **官方传播：** [News from Google（2026-12-23）](https://x.com/newsfromgoogle/status/2135763894199050439)；官方 oEmbed 返回成功，直接访问 X 受限。正文以 Google 官方博客为准。
- **核对范围：** 博客完整正文、编号 1–70 的全部技巧及文中相关入口；并通读 4 月 1 日 Gemini API Docs MCP 与 Agent Skills 专文。未逐个安装、调用或实测商业服务；未将全部外链文章视为已通读。
- **通读：** 已完成
- **沉淀到 wiki：** [Google 年度 AI 工作流指南](../../wiki/entities/google-ai-tips-2026.md)

## 全部条目按主题重新归纳

下表是按原文编号覆盖的自主归纳，不逐条转载提示词或产品操作说明。

| 原文编号 | 主线 | 归纳 |
|---|---|---|
| 1–5 | 文档与数据 | 求职文档、语音转写、会议翻译、表格批量补全和 Markdown 协同编辑；表格批量 AI 功能声称可处理最多 3,000 单元格，应复核每格引用。 |
| 6–9 | 工作流复用 | Chrome Skills 保存重复提示，Gmail 查找并总结长线程，Workspace Studio 组织会议记录及待办，Vids 辅助生成短片（当时的限额优惠有截止日期）。 |
| 10–13 | 持久上下文与实时助理 | Gemini 项目笔记本整理文件/聊天/指令，导入其他服务记录和偏好，Live 结合相机或屏幕，日历和邮件支持语音交互。 |
| 14–19 | 多端与任务代理 | Pixel 组件、Chrome 自动浏览、Gemini Agent 任务管理与确认、语音转写整理、Search Live、持续关注主题；区别用户输入、工具权限与执行状态。 |
| 20–26 | 学习和视觉交互 | Canvas 问答及计算器、笔记音频、演示素材、交互式 3D、搜索测验、圈选多物体和翻译发音练习。 |
| 27–33 | 编程和模型工具 | Antigravity 本地或云端智能体；草图到网页；AI Studio 全栈及 Android 原型；Genie 生成交互场景；MCP+Skills；按范围切片输入文件；Gemma 4 本地模型选型。 |
| 34–41 | 个性化与消费 | 自愿连接个人数据，跨标签归纳，邮件订阅管理，Lens 检索、预算购物、购物车和价格提醒、智能家居连续对话。 |
| 42–48 | 生活服务 | 房间布置、试穿、相册衣橱、食材替换、健康订阅服务、媒体推荐。生成预览不等于真实测量或临床建议。 |
| 49–55 | 旅行与导航 | 旅行计划、眼镜翻译与方向、机票搜索、Ask Maps、地点收藏、语音导航、预算和价格监控。 |
| 56–61 | 个人媒体 | 视频混剪、节奏匹配、照片问答和编辑、年度回顾、个性化生图与局部修改。 |
| 62–70 | 安全与家庭 | 家庭设备管理、SynthID 水印识别、广告透明度、账号安全、诈骗提示、来电筛查、屏幕时间和恢复联系人。 |

## 工程相关直接入口

- [Chrome Skills](https://blog.google/products-and-platforms/products/chrome/skills-in-chrome/)：保存反复使用的提示。
- [Gemini Agent](https://blog.google/innovation-and-ai/products/gemini-app/new-gemini-agent/)：具备工具和任务交互的用户侧代理。
- [Antigravity](https://blog.google/innovation-and-ai/technology/developers-tools/google-antigravity-varun-mohan/) 与 [Remote Agents](https://antigravity.google/blog/antigravity-mobile/)：本地入口和符合条件的云端异步任务，文中提到隔离工作区及 /swarm。
- [AI Studio 全栈开发](https://blog.google/innovation-and-ai/technology/developers-tools/full-stack-vibe-coding-google-ai-studio/) / [I/O 2026](https://blog.google/innovation-and-ai/technology/developers-tools/google-ai-studio-io-2026/)：生成应用原型、接入 Firebase 或 Workspace，以及 Kotlin/Compose Android 原型和浏览器模拟器。
- [Gemini API Docs MCP 与 Agent Skills 原文](https://blog.google/innovation-and-ai/technology/developers-tools/gemini-api-docsmcp-agent-skills/)（Trey Nguyen，2026-04-01）：官方报告在自己的评估集上联合使用两者得到 96.3% 通过率，相对普通提示每个正确答案消耗 token 少 63%；该简短文章没有报告任务完整分布或机器人验证。配置入口：[官方开发文档](https://ai.google.dev/gemini-api/docs/coding-agents)。
- [文件切片](https://blog.google/innovation-and-ai/technology/developers-tools/file-slicing-controls/)：限制 PDF 页、表格范围、音视频时段或文档内容层；作者称按处理片段计费。
- [Gemma 4](https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4/) / [12B](https://blog.google/innovation-and-ai/technology/developers-tools/introducing-gemma-4-12b/)：开源权重家族面向端侧至工作站的不同规格。
- [Project Genie 提示技巧](https://blog.google/innovation-and-ai/models-and-research/google-deepmind/tips-prompt-writing-project-genie)：生成可交互场景的产品示例，不能代替经标定的物理仿真器。

## 事实边界

这是年度产品使用说明，不是一项统一模型发布或实验报告；产品可用性、额度、订阅、地区、设备或账号要求会变化。没有实际执行云端代码任务、浏览器操作、模型推理或机器人评测；不存在本文共同发布的训练代码或机器人检查点。SynthID 可检测其适用水印，不应等同于检测一切 AI 生成内容。上文的数字来自官方作者描述，不代表独立复现。
