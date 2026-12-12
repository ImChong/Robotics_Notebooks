---
type: entity
tags: [entity, llm-agents, agent-infrastructure, skills, messaging-gateway, voice, openclaw, embodied-ai]
status: complete
updated: 2026-12-12
related:
  - ./rosclaw.md
  - ./roboclaw.md
  - ./philia.md
  - ./hermes-agent.md
  - ./deepseek-harness.md
  - ./sciencediscovery.md
  - ./openjiuwen.md
  - ./cli-anything.md
  - ./deeptutor.md
  - ./sensenova-skills.md
  - ./paper-skillcorpus.md
  - ./paper-harnessbank.md
  - ./openless.md
  - ../queries/humanoid-voice-interaction-pipeline.md
  - ../tasks/vision-language-navigation.md
  - ../concepts/hierarchical-quadruped-navigation-stack.md
  - ../overview/quadruped-vln-embodied-workshop.md
  - ./quadruped-robot.md
sources:
  - ../../sources/sites/openclaw-ai.md
  - ../../sources/repos/openclaw.md
  - ../../sources/courses/quadruped_vln_embodied_workshop_2day.md
  - ../../sources/blogs/wechat_guyue_rosclaw_ros2_natural_language.md
original:
  - ../../sources/sites/openclaw-ai.md
  - ../../sources/repos/openclaw.md
summary: "OpenClaw（openclaw.ai / openclaw/openclaw）：开源个人 AI 助手与 agent harness——本地技能、多通道消息与持久记忆；具身场景作语音/自然语言控制平面，可经 Robot Gateway（Philia）或 RosClaw 插件直连 ROS2。"
---

# OpenClaw

**OpenClaw**（[openclaw.ai](https://openclaw.ai/)，[GitHub: openclaw/openclaw](https://github.com/openclaw/openclaw)）是开源 **个人 AI 助手 / agent harness**：在用户自有机器上驻留，通过消息通道与技能目录执行任务。具身与四足课程中，它常作为 **语音/自然语言 → 机器人技能** 的控制平面，而非底层运动控制器。

## 一句话定义

**把「能听懂话、能调技能、能记上下文」的助手运行时装在你自己的电脑/工控机上，再通过技能或 Robot Gateway 接到导航与真机执行。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| OpenClaw | OpenClaw personal agent | 本页开源助手运行时 |
| ASR | Automatic Speech Recognition | 语音→文本，语音控机入口 |
| TTS | Text-to-Speech | 文本→语音反馈 |
| VLN | Vision-Language Navigation | 语言条件下的导航执行下游 |
| MCP | Model Context Protocol | 工具/上下文扩展协议生态之一 |
| Gateway | Robot Gateway | Philia 等系统中的真机能力契约层 |

## 为什么重要

- **课程项目锚点：** 四足×VLN 实战营 Day1 项目即为 **部署 OpenClaw 做四足语音指令控制**——需要独立实体页，而不是只在 Philia/SenseNova 脚注里出现。
- **可信任网关 + 可隔离执行：** 由美国 501(c)(3) 非营利组织 **OpenClaw Foundation** 独立托管（全栈 MIT 许可、无付费版），将「Gateway 控制平面（会话/渠道/凭证/策略代码执行）」与「可移动/可沙箱化的工具执行面」解耦，可同时覆盖个人笔记本助手与团队/具身共享网关场景。
- **控制平面 ≠ 运动策略：** OpenClaw 负责会话、记忆、技能路由；`cmd_vel` / 步态 / 力矩仍由 [分层导航栈](../concepts/hierarchical-quadruped-navigation-stack.md) 与底层 SDK 负责。
- **生态可组合：** 技能目录（如 `~/.openclaw/skills/`）可装 [SenseNova-Skills](./sensenova-skills.md)；亦可经 [CLI-Anything](./cli-anything.md) Hub meta-skill 发现/安装专业软件 CLI；物理多机扩展见 [Philia](./philia.md)；ROS2 通用工具面见 [RosClaw](./rosclaw.md)；跨本体具身助手对照 [RoboClaw](./roboclaw.md)；对照 agent OS 见 [Hermes Agent](./hermes-agent.md)。

## 核心机制

```mermaid
flowchart LR
  VOICE["语音 / IM / CLI"] --> ASR["ASR / 文本通道"]
  ASR --> OC["OpenClaw 控制平面<br/>记忆 · 技能 · 规划"]
  OC --> SK["Skills<br/>~/.openclaw/skills"]
  OC --> GW["Robot Gateway<br/>可选 · Philia"]
  SK --> NAV["导航 / VLN 技能"]
  GW --> ROBOT["四足 / 人形执行栈"]
  NAV --> ROBOT
```

| 层次 | 职责 |
|------|------|
| **交互与通道** | 20+ IM 通道（WhatsApp/Telegram/Discord/Slack/Signal/iMessage 等）、WebChat、CLI/TUI 与桌面/移动伴侣节点（`role: node`，提供语音、`camera.*`、`screen.record` 等本地能力） |
| **Gateway 控制平面** | 单一常驻进程多路复用端口（默认 `127.0.0.1:18789`），负责 TypeBox→JSON Schema 协议校验、`connect.challenge` v3 设备配对、会话串行队列（`activeWriterRunId` 事务围栏）与策略代码门控 |
| **Runtime 与技能** | 严格解耦 **Provider → Model → Agent Runtime/Harness → Channel**：支持内置 `openclaw` 循环与 `codex`/`copilot` 等插件化 harness（及 ACP/CLI 后端）；按 7 级优先级加载 `SKILL.md` 并原生支持 MCP client/server 与 A2A 1.0 |
| **记忆与执行** | **Memory Core**（纯文本 + SQLite/Postgres 索引）按 Instructions / Curated Core（`MEMORY.md`、`USER.md`）/ Episodic / Prospective / Review（`DREAMS.md`）分层；写路径强制 `owner`/`agent`/`untrusted`/`system` 溯源与 taint 传播，后台 Dreaming 晋升结构性排除 `untrusted`/`system`；执行侧支持宿主直跑或 Docker/Podman/SSH/OpenShell/Crabbox 沙箱与 Robot Gateway 契约调用 |

## 源码运行时序图

入口命令：`openclaw onboard --install-daemon` 完成配置后，运行 `openclaw gateway`（`openclaw.mjs` → `src/entry.ts` → `src/cli/gateway-cli/run.ts`）启动 Gateway，再由 IM 通道插件或 `openclaw agent` 驱动一轮对话。

```mermaid
sequenceDiagram
  autonumber
  participant U as 用户 IM 或 CLI
  participant E as openclaw.mjs 与 src/entry.ts
  participant G as gateway-cli/run.ts 与 server-start.ts
  participant CH as 通道插件 extensions/telegram 等
  participant D as auto-reply/dispatch.ts
  participant R as reply/get-reply.ts 与 agent-runner
  participant A as embedded-agent-runner/run-orchestrator.ts
  participant S as skills/runtime/embedded-run-entries.ts
  U->>E: openclaw gateway
  E->>G: runCli 后 runGatewayLoop 调用 startGatewayServer 默认端口 18789
  G->>CH: 网关启动后各通道监听入站消息
  U->>CH: 发送文本或语音消息
  CH->>D: dispatchInboundMessage 带 MsgContext 与回复调度器
  D->>R: dispatchReplyFromConfig 经 getReplyFromConfig 进入 runPreparedReply
  R->>S: resolveEmbeddedRunSkillEntries 加载工作区技能快照
  R->>A: runReplyAgent 调用 runEmbeddedAgent
  loop 模型推理与工具调用
    A->>A: subscribeEmbeddedAgentSession 订阅流式助手文本与工具事件
  end
  A-->>R: 返回回复载荷与用量
  R-->>CH: 回复调度器投递
  CH-->>U: 通道回复消息
```

图依据：`openclaw/openclaw@927fb5a5f`（2026-12-07 核对），通读了 README 快速开始与 `docs/concepts/agent-loop.md`，并核对 `openclaw.mjs`、`src/entry.ts`、`src/cli/gateway-cli/run.ts`、`src/gateway/server-start.ts`、`src/auto-reply/dispatch.ts`、`src/auto-reply/reply/` 下 dispatch-from-config、get-reply、agent-runner-embedded-candidate、`src/agents/embedded-agent-runner/run-orchestrator.ts` 与 `src/skills/runtime/embedded-run-entries.ts` 的入口与调用关系；仓库体量很大（约 6.9 万文件），工具执行、记忆、沙箱与各通道细节未逐一展开；未安装、未配置模型密钥、未实际运行。机器人接入（Philia 或 RosClaw）属于外部插件与网关，不在本仓库的该调用链内，故图中未画。

## 工程实践

| 场景 | 做法 |
|------|------|
| 快速安装与自检 | 一键脚本 `curl -fsSL https://openclaw.ai/install.sh \| bash`（或 `npm install -g openclaw@latest` 需 Node 24.16+/26.1+），随后 `openclaw onboard --install-daemon`、`openclaw gateway status`；配置升级迁移用 `openclaw doctor --fix`，安全基线核查用 `openclaw security audit --deep` |
| 沙箱与密钥隔离 | 生产或半可信输入建议开启 `agents.defaults.sandbox.mode`（如 `"non-main"` 或 `"all"`，可选 Docker/Podman/SSH/OpenShell/Crabbox 后端）与 `workspaceAccess: "ro"`/`"none"`，凭证统一走 `SecretRefs` + `openclaw secrets audit --check` |
| 四足语音最小闭环 | ASR → OpenClaw 技能「导航到 X」→ 发布目标点/字符串给 Nav2 或 VLN 节点 → TTS 反馈 |
| 与 Philia 对齐 | 控制平面保持 OpenClaw；真机能力进 Gateway manifest，避免 LLM 直接吐电机命令 |
| ROS2 + IM | 装 [RosClaw](./rosclaw.md) 插件：`docker compose` 演示或 `rosbridge` 连真机；配置 `/estop` 旁路 |
| 插件与技能扩展 | 外部集成优先用 bundle 插件或 `SKILL.md` 挂到 `<workspace>/skills` / `~/.openclaw/skills/`；深度生命周期钩子（`before_tool_call`、`before_agent_reply` 等）用 `openclaw.plugin.json` 代码插件并配置 `plugins.allow` |
| 调试 | 先验证纯文本技能路由与 `openclaw sandbox explain`，再接通语音与真机；打断（barge-in）见 [语音交互流水线](../queries/humanoid-voice-interaction-pipeline.md) |

## 局限与风险

- **默认未开启沙箱与命令审批：** 默认面向单人可信操作者，工具直接在宿主执行；若接入外部不可信消息源或团队协作，必须显式启用沙箱、`tools.elevated` 限制与 `gateway.roles` 最小权限。
- **单 Gateway 即单信任域：** 角色与会话归属是协作护栏而非强隔离边界；互不信任的多租户须拆分为独立 Gateway（独立 OS 用户或主机）。
- **原生插件与 ClawHub 风险：** 代码插件在 Gateway 进程内运行且不受沙箱隔离；ClawHub 的 VirusTotal / ClawScan 扫描状态可能处于待定或过期，仍需通过 `plugins.allow`、`security.installPolicy` 与人工审计把关。
- **不是运动栈：** 不会替代 SLAM、局部规划或 RL locomotion（物理急停须独立于对话与 AI 链路）。
- **课程实现差异：** 各实训营对「OpenClaw 控四足」的桥接脚本可能私有，本页描述的是 **公开运行时角色与官方核心机制**，不是某一闭源课件的逐行复现。

## 关联页面

- [RosClaw](./rosclaw.md) — OpenClaw 插件：IM 自然语言 → ROS2 工具集
- [RoboClaw](./roboclaw.md) — SJTU MINT 跨本体具身助手（对照）
- [Philia](./philia.md) — OpenClaw + Robot Gateway 多机器人助手
- [Hermes Agent](./hermes-agent.md) — 对照开源 agent OS
- [ScienceDiscovery](./sciencediscovery.md) — 本地科研工作台（文献 MCP + 沙箱）；不是语音控机平面
- [openJiuwen](./openjiuwen.md) — WorkSwarm 自称覆盖 Claw 类个人助手模式
- [DeepSeek Harness](./deepseek-harness.md) — DeepSeek 官方插件化 coding harness（Cordis；非具身控制平面）
- [CLI-Anything（HKUDS）](./cli-anything.md) — 生成/分发 agent-native 软件 CLI；OpenClaw 为 SKILL 宿主之一
- [DeepTutor（HKUDS）](./deeptutor.md) — 辅导工作区；可 consult OpenClaw 并安装 ClawHub skills
- [SkillCorpus](./paper-skillcorpus.md) — 社区 `SKILL.md` 策展语料；OpenClaw 为其端到端评测 harness 之一
- [HarnessBank](./paper-harnessbank.md) — 冻结模型下进化宿主 harness（与技能层互补）
- [OpenLess](./openless.md) — 桌面语音→润色文本（对照：写作输入 vs 助手技能路由）
- [人形语音交互流水线](../queries/humanoid-voice-interaction-pipeline.md)
- [LearnPrompt](learnprompt.md) — 中文 [OpenClaw 架构导读](https://www.learnprompt.pro/agent-frameworks/openclaw-architecture-guide/) 与 Agent Skills 路径
- [四足×VLN 实战营总览](../overview/quadruped-vln-embodied-workshop.md)
- [视觉–语言导航](../tasks/vision-language-navigation.md)
- [Robot Agent Harness · 机器人智能体执行框架](../methods/robot-agent-harness.md)：对照以技能契约和执行边界连接自然语言规划与机器人控制的执行框架。

## 参考来源

- [OpenClaw 官网](../../sources/sites/openclaw-ai.md)
- [OpenClaw 代码仓](../../sources/repos/openclaw.md)
- [四足×VLN 实战营课程大纲](../../sources/courses/quadruped_vln_embodied_workshop_2day.md)
- [古月居：RosClaw / ROS2 自然语言控制](../../sources/blogs/wechat_guyue_rosclaw_ros2_natural_language.md)

## 推荐继续阅读

- 官网与安装：<https://openclaw.ai/>
- 官方文档：<https://docs.openclaw.ai/>
- 仓库：<https://github.com/openclaw/openclaw>
- 架构与设计愿景：<https://github.com/openclaw/openclaw/blob/main/VISION.md>
