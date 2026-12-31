---
type: entity
project_id: mossdive-mosmos
project: https://mosmos.io/#mossdive
status: complete
updated: 2026-12-31
tags: [speech, real-time, multimodal, computer-use, agentic-robotics, tool-use]
summary: "Mossdive（纸飞机）将 MOSS-Live 全双工实时音视频交互接入 MosMos macOS 桌面 beta；用户边说边看，系统可执行桌面动作并接受中途修订。公开 SDK 仅是独立应用接入能力，非桌面核心。"
original:
  - ../../sources/sites/mosmos-mossdive.md
  - ../../sources/sites/moss-live-1-1-api.md
sources:
  - ../../sources/sites/mosmos-mossdive.md
  - ../../sources/sites/moss-live-1-1-api.md
  - ../../sources/repos/mosslive-sdk.md
related:
  - ./moss-live.md
  - ./openai-skydive.md
  - ../methods/humanoid-voice-interaction.md
  - ../methods/robot-agent-harness.md
---

# Mossdive（纸飞机）：全双工桌面操作

## 一句话定义

模思智能把 MOSS-Live 的实时听说与视觉感知用于 MosMos 的 macOS 桌面操作，用户可以一边观察、一边说话并修订任务目标；这是一种电脑交互产品而非人形动作策略。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| GUI | Graphical User Interface | 屏幕可见的应用交互界面 |
| API | Application Programming Interface | 独立应用集成实时模型的接口 |
| SDK | Software Development Kit | 客户自定义执行器与会话接入工具 |
| PCM | Pulse-Code Modulation | 实时 WebSocket 音频样本编码 |

## 为什么重要

普通回合制助手在任务执行期间常阻断交互。全双工前台与后台执行分开，允许用户在较慢操作期间提出更正。对机器人 HRI/Harness 的启示是低延迟话轮与动作完成核验可以独立设计，而不是将桌面模型输出直接接到电机。

## 核心信息

| 字段 | 内容 |
|---|---|
| 发布方 | 模思智能（MOSS AI） |
| 发布日期 | 2026-12-30（官方账号发布，MosMos macOS beta） |
| 官方入口 | [MosMos](https://mosmos.io/) · [发布原帖](https://x.com/MOSS_Global/status/2138114091411722628) |
| 访问 | 邀请制内测，产品主页开放下载入口；本次未申请或安装 |
| 输入 / 输出 | 实时声音与屏幕内容 → 语音对话和桌面动作；内部模型接口未公布 |

## 核心原理

- 发布方明确指出产品由 [MOSS-Live](moss-live.md) 驱动，并可在桌面操作期间保持对话；其底座公开描述采用前台话轮模型、后台推理工具及共享任务协调层。下图只表达可核查的产品行为与已公布底座角色，不反推桌面执行器实现。
- 官方发布的 Gmail 示例便于区分对话与任务状态：用户在草稿生成中修订目标，系统保留原截止时间、调整内容且询问发送。飞书示例先创建会议、再补提醒。这些是演示的行为，不证明每类外部操作都有一致的权限门控。
- 对比 [Skydive](openai-skydive.md)，二者共同方向是实时视觉、自然语音和软件操作。是否使用相同模型、动作表示、工具权限或延迟机制没有公开证据，不能将“中国版”作为架构等同性或性能排名。

## 流程总览

```mermaid
flowchart LR
  U["用户持续说话与临时修订"] --> M["MOSS-Live 交互底座"]
  S["应用屏幕"] --> M
  M --> V["实时语音回报"]
  M --> D["Mossdive 桌面操作能力"]
  D --> A["现有应用或脚本工具"]
  A --> S
  V --> U
```

## 源码运行时序图

**Mossdive 核心不适用**：官网及发布线程没有桌面操作源码与模型权重。如下是公开 **MOSS-Live 配套 SDK（0.2.0）** 的真实委派调用链，非 Mossdive 内部时序。依据 [SDK tarball 与核读归档](../../sources/repos/mosslive-sdk.md) 中的 `sdk/index.mjs`；客户端通过 `attachDelegation` 安装监听，也可由 `connectLive` 创建连接。

```mermaid
sequenceDiagram
  autonumber
  participant S as MOSS-Live server
  participant B as attachDelegation
  participant Q as createDelegationBridge
  participant R as custom run
  S->>B: session.delegation.created
  B->>Q: handle JSON event
  Q->>Q: 去重与任务排队
  Q->>R: run with signal and reportProgress
  R-->>Q: 公开进度或最终结果
  Q->>S: append progress or result
  S-->>Q: appended ack
  opt 服务器取消
    S->>B: session.delegation.cancelled
    B->>Q: handle cancellation
    Q->>R: abort signal
  end
```

## 评测与证据边界

发布者列出 10 个原速演示说明：微信、飞书日历、网易云、Google Flights、Bilibili、Gmail、赛车、Fruit Ninja、Tetris 和 Blender。其中文字报告 Tetris 不到 90 秒消除 60 行、接近 30,000 分；Blender 可用 Python 生成可编辑的键盘。单次演示、游戏得分和桌面操作不等于公开任务集成功率、连续控制频率或鲁棒性。赛车虽使用机器人手臂表述，发布文本没有实体硬件测试协议；本次未独立查看完整视频或复现。

截至 2026-12-31 未见 Mossdive 专属论文、代码、权重、数据集、标准化任务统计、端到端延迟分布或真实机器人验证。底座 MOSS-Live 的公开对话指标不自动转移到该产品。

## 工程实践

官方 1.1 模型公开 [WebSocket 与 WebRTC 文档](../../sources/sites/moss-live-1-1-api.md)。WebSocket 支持屏幕/摄像头与语音流，音频 16 kHz 输入、48 kHz 输出，播放期间持续收音并根据实际播报进度回执。WebRTC 适于浏览器双向语音，不包括视频通道。公开 `@mossai/mosslive@0.2.0` MIT SDK 支持自定义后台执行器或 Pi；本次实际下载官方 0.1.0/0.2.0 发布包，从各自 CLI 生成示例适配器，独立运行各 3/3 契约测试通过（仅模板）。

若借鉴给机器人端，建议把话轮打断、任务取消接收及物理停稳三个事件分别记录时间戳，使用已有安全控制器、权限门控与现场可观测完成条件；语音取消不是硬件急停。先在仿真和无副作用任务中独立验收。没有连接真实 MOSS API 或真实设备执行。

## 局限与风险

屏幕/麦克风授权涉及私密内容；产品官网宣称部分语音识别可离线，不代表 Mossdive 桌面操作可以离线运行。发布方未给出核心实现，配套 SDK 的 MIT 许可不覆盖桌面产品；对 GUI 桌面典型任务与物理操作测试必须分别验收。

## 关联页面

- [MOSS-Live](moss-live.md)：全双工对话底座。
- [OpenAI Skydive](openai-skydive.md)：同类桌面交互产品，非相同架构或基准。
- [人形机器人智能语音交互](../methods/humanoid-voice-interaction.md)：话轮与动作安全控制分别验证。
- [机器人智能体执行框架](../methods/robot-agent-harness.md)：任务契约、执行进展、取消与结果确认。
- [智能体机器人纵深路线](../../roadmap/depth-agentic-robotics.md) Stage 1。

## 参考来源

- [官方产品与发布原帖归档](../../sources/sites/mosmos-mossdive.md)
- [MOSS-Live 1.1 官方模型和场景指南](../../sources/sites/moss-live-1-1-api.md)
- [MOSS-Live SDK 代码发行与契约测试](../../sources/repos/mosslive-sdk.md)

## 推荐继续阅读

- [MosMos 桌面助手](https://mosmos.io/#mossdive)
- [MOSS-Live 1.1 实时接口](https://platform.moss.cn/docs/scenarios/moss-live)
