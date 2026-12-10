---
type: entity
project_id: moss-live
project: https://www.moss.cn/en/models/moss-live
tags: [speech, multimodal, real-time, tool-use]
status: complete
updated: 2026-12-08
summary: "OpenMOSS 的全双工实时交互系统：前台持续处理音视频与话轮，后台异步推理和调用工具，协调层交换上下文、记忆和任务状态。"
original: ../../sources/sites/openmoss-moss-live.md
sources:
  - ../../sources/sites/openmoss-moss-live.md
related:
  - ../methods/humanoid-voice-interaction.md
  - ../methods/robot-agent-harness.md
  - ./paper-realtime-venus.md
---

# MOSS-Live: A Full-Duplex Real-Time Interaction System / 全双工实时交互系统

## 一句话定义

MOSS-Live 是 OpenMOSS 的实时音视频交互系统，在模型发声时仍接收新输入，也能在后台运行工具而不中断前台对话。

## 英文缩写速查

| 缩写 | 英文全称 | 本页含义 |
| --- | --- | --- |
| API | Application Programming Interface | 官方实时服务接口 |
| PCM | Pulse-Code Modulation | WebSocket 传输的音频样本格式 |

## 为什么重要

能听见新声音不等于该交出话轮。语音交互要分别测试附和、用户真正插话和旁人交谈，也要看后台任务尚未完成时能否继续聊。

## 核心原理

前台模型处理视听输入、话轮和语音生成；后台模型负责较慢的推理和工具调用。协调层保存任务状态和共享上下文，把后台结果在适合的时点带回对话。

```mermaid
flowchart TD
    A["并行送入实时语音与视觉"] --> B["前台判断继续、等待或让出话轮"]
    B --> C["实时语音输出"]
    B --> D["协调层记录上下文和任务状态"]
    D --> E["后台推理与工具"]
    E --> D
    D --> B
```

## 源码运行时序图

**不适用**：该节点对应公司/硬件平台、商业系统、课程大纲、综述文章或基准平台实体，未归档并审计可独立运行的核心源码入口。

## 工程实践

下图依据官方 `moss-live-1.0` 接口文档，不是对未公开服务端源码的逆向。客户端应在播放期间继续发送麦克风样本（16 kHz 单声道 PCM）；服务端语音输出是 48 kHz 单声道 PCM。播放确认按实际播放进度发送，不按音频包到达时间发送。

```mermaid
sequenceDiagram
    participant C as 客户端
    participant S as 实时 API
    C->>S: 建立连接并 attach_session
    S-->>C: session_attached
    C->>S: 持续发送麦克风音频
    S-->>C: 返回语音分块与对应标识
    C->>S: 按实际进度确认播放完成的分块
    opt 收到 response.audio.stop
        S-->>C: 停止指定话轮
        C->>C: 停播并清空该话轮的排队音频
        C->>S: playback.stopped 与实际播放进度
    end
    C->>S: 保持会话并继续收音
```

## 评测与局限

官方表中，FDB v3 的工具使用成功率为 51.00%，和 SeedDuplex 并列；该场景的响应延迟为 2.36 秒，不是所有对话路径的端到端延迟。τ-Voice 的多轮任务成功率为 57.93%，低于同表 GPT-Live-1 的 67.68%。不要把部分选择性指标领先解读成全部评测领先。会议、路线规划和现场导览是官方演示，并非机器人控制验证。

固定 GitHub 版本仅含文档与展示素材，未见完整服务端实现、模型权重或根目录许可证。本次查阅了发布资料和 API，未连接付费服务或跑评测。

## 关联页面

- [人形机器人语音交互](../methods/humanoid-voice-interaction.md)：把语音话轮与机器人动作调度分开。
- [机器人智能体 Harness](../methods/robot-agent-harness.md)：理解后台任务、工具状态和前台回报的边界。
- [Realtime-Venus](./paper-realtime-venus.md)：对照另一种实时交互方案。

## 参考来源

- [官方发布与评测归档](../../sources/sites/openmoss-moss-live.md)

## 继续阅读

- [官方实时 API 接入指南](https://platform.moss.cn/en/docs/scenarios/moss-live/)
