---
type: entity
project_id: miniskydive
arxiv: "2612.35593"
project: "https://miniskydive.github.io/"
code: "https://github.com/MiG-NJU/MiniSkydive"
tags: [paper, cua, full-duplex, agent, memory]
status: complete
updated: 2026-12-29
summary: "MiniSkydive 将实时桌面感知、快速动作、后验慢推理和历史召回组合为免训练全双工智能体。"
original:
  - ../../sources/papers/miniskydive-arxiv-2612-35593.md
sources:
  - ../../sources/papers/miniskydive-arxiv-2612-35593.md
  - ../../sources/repos/miniskydive.md
  - ../../sources/sites/miniskydive.md
related:
  - ../methods/agent-tool-use-interface.md
  - ../methods/robot-agent-harness.md
  - ./openai-skydive.md
---

# MiniSkydive：免训练全双工桌面智能体

[论文](https://arxiv.org/abs/2612.35593) · [项目页](https://miniskydive.github.io/) · [代码](https://github.com/MiG-NJU/MiniSkydive) · [Arena](https://huggingface.co/spaces/lxysl/skydive-arena)

## 一句话定义

让普通视觉语言模型在听语音、看屏幕和执行过程中持续接受新事件，并在快速动作后按需慢推理和复核。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| CUA | Computer-Use Agent | 电脑操作智能体 |
| VAD | Voice Activity Detection | 语音活动检测 |
| ASR | Automatic Speech Recognition | 语音识别 |
| CoT | Chain of Thought | 推理过程 |
| KV | Key-Value Cache | 上下文注意力缓存 |
| NCCS | Nested Chain Completion Score | 嵌套请求完成分数 |

## 为什么重要

固定目标的桌面基准不包含真实时间推进；实时智能体必须处理过期观测、用户中途更正、状态验证与长期记忆。对具身系统上层调度有参考价值，但不是低层电机策略。

## 核心原理

1. 音视频流独立采集，部分语音和屏幕变化唤醒执行；System 1禁推理逐行发动作。
2. System 2在动作后、进展停滞或需验证时读取同一上下文和最新屏幕，写入计划/记忆；非两个不同模型。
3. 固定目标及提示、过滤沉默轮次，压缩旧图；外部日志和原始帧按时间查回。取消待执行动作不能逆转已经完成的操作。

## 流程总览

```mermaid
flowchart TD
 A["语音与屏幕连续事件"] --> S["快速 System 1"]
 S --> X["分行执行"]
 X --> F["动作后截图"]
 F --> R["慢速 System 2 验证"]
 R --> C["共享上下文与计划"]
 C --> S
 C --> H["压缩历史"]
 H --> R
 A --> B["中断待执行动作"]
 B --> S
```

## 实验结果与基线对比

| 评测 | 作者报告 |
|---|---|
| OSWorld-Verified 360项30步 | 平均47.5，严格成功47.2%，16.8步；同底座传统47.2/46.7%/20.6步 |
| Arena13项 | 453/1000 vs Open-Skydive226.8、Skydive814.7 |
| OmniInteract250视频 | Global .4940，NCCS .5309，首输出token865ms |
| OSWorld 20任务计时子集 | 最终成功75%同基线，p50首动作806ms vs2702ms，墙钟109.2s vs142.7s |
| Arena Robot | 456 vs Skydive311，网页模拟任务评分，非真机 |

消融：移除后验推理OSWorld掉至21.7，移除共享上下文Arena掉至267.7，移除滚动记忆280.8。关闭silent过滤总体Global反而.5468而长视频1QnA和召回变差，不能只看聚合值。

## 工程实践与代码执行时序

```mermaid
sequenceDiagram
 participant P as 感知
 participant R as Runtime
 participant M as 共享模型
 participant E as 执行接口
 P->>R: submit_partial_speech 或屏幕事件
 R->>M: fast context
 M-->>R: 动作流
 R->>E: 调度待执行命令
 E-->>R: 结果与新截图
 R->>M: reflect 更新计划
 M-->>R: 状态与计划
 P->>R: 新语音或 stop
 R->>R: 取消剩余队列并重新感知
```

应用0.2.1可接HTTP VLM、Realtime或Gemini Live；默认本地ASR与论文配置不同。macOS主要支持，Windows/Linux/Android预览。历史保存是显著隐私成本：当前默认最多4000图、1GiB，最低64张；旧日志可能仍在。仅本地可信权限运行，不将无登录API暴露至公网；不要将外部内容视为执行授权。

## 局限与风险

作者报告、未独立模型评测；真正执行时必须有明确权限、确认和取消边界；前置推理仍适合复杂不可逆步骤。论文在高频反射及音乐线索任务失分，后台竞争和语音转写有局限。原始pytest缺依赖，合成历史/前缀检查3通过。不是闭源Skydive权重或物理机器人控制器。

## 结论

将感知、行动和任务级复核独立调度能改善交互响应，仍须保证实时状态新鲜、可取消、可验证，并将低层安全放在模型之外。

## 关联页面

- [工具调用接口](../methods/agent-tool-use-interface.md)
- [机器人智能体 Harness](../methods/robot-agent-harness.md)
- [OpenAI Skydive](openai-skydive.md)

## 参考来源

- [论文通读](../../sources/papers/miniskydive-arxiv-2612-35593.md)
- [源码核对](../../sources/repos/miniskydive.md)
- [项目与基准](../../sources/sites/miniskydive.md)

## 推荐继续阅读

- [Arena任务及实验附录](https://arxiv.org/pdf/2612.35593v1)
