---
type: entity
project_id: realtime-venus
arxiv: "2609.13814"
code: https://github.com/inclusionAI/Realtime-Venus
tags: [ant-group, tsinghua, full-duplex, multimodal, speech, agent-harness]
status: complete
updated: 2026-12-04
summary: "Realtime-Venus 将持续收听、观看与原生语音回复放在实时前台，把耗时任务异步交给 Harness，再把结果送回同一会话。"
original:
  - ../../sources/papers/realtime_venus_arxiv_2609_13814.md
---

# Realtime-Venus：支持异步委派的全双工交互系统 / A Full-Duplex Interaction System with Asynchronous Delegation

## 一句话定义

Realtime-Venus 让用户在后台任务执行期间继续和助手说话：前台继续感知、判断何时说话及处理打断，后台完成委派后把结果送回原会话，由前台择机播报。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| FDB | Full-Duplex-Bench | v1.5 测重叠语音，v3 测语音工具调用 |
| VLM | Vision-Language Model | Omni 前台同时接收图像与声音 |
| SFT | Supervised Fine-Tuning | 利用带时间对齐的交互轨迹做监督后训练 |
| MAD | Median Absolute Deviation | 长视频检索中按跨帧区分力加权查询 token |

## 核心信息

| 项目 | 内容 |
|---|---|
| 机构 | 蚂蚁集团（Venus Team）与清华大学 |
| 论文 | arXiv:2609.13814v3，2026-09-23 修订 |
| 模型 | Omni 与 Audio，分别训练的 9B 前台；Omni 面向音视频，Audio 面向语音 |
| 开放情况 | GitHub 公开推理入口、Harness 和浏览器 Demo；Hugging Face 同仓发布两套权重及自定义模型代码 |

## 为什么重要

语音助手除了回答得对，还要在用户插话时及时停下，不因一句「嗯」或旁人说话就打断自己。工具较慢时，继续接收用户的修正也比阻塞整个会话更有用。这个系统把对话时机与任务执行拆开，还单独跟踪「已完成」和「已播报」。

## 核心原理

- **同一条时间轴，两个循环。** 前台基于 MiniCPM-o 4.5 的流式架构，以一秒为单位处理输入并选择听或说。Omni 交错处理帧与对齐的音频，Audio 不接收图像；输出文本和隐状态驱动语音 token 与波形生成。尚未播出的部分能因用户打断调整。
- **冻结委派当时的证据。** 私有委派片段开头确定输入时间和序列边界，闭合才登记任务。同一标识最多登记一次；截取的媒体不能包含之后到达的观测，历史助手语音也须已确认播放。后台路由后执行多模态、通用任务或已注册技能，整理回复并清除保留控制文本。
- **回到原会话。** 后台结果不是直接播放；服务端在允许的输入边界注入私有结果，前台选择播报时机。任务完成、准备交付、交付完成分别记状态；带语音的结果还要等生成完成与相关播放确认。
- **长期视频记忆不改权重。** 运动补偿预测成本决定哪些帧写入长记忆，不影响短窗正常处理。检索按查询 token 的细粒度相似度和候选帧新颖性选历史画面，取邻近音频并按时间重新拼接；这不是保留完整视频。
- **后训练。** 两套前台共同采用离线理解、主动与全双工交互、委派流程等数据组合；将接话、打断、请求后台任务和接收结果训练为时间线上不同决策。

```mermaid
flowchart LR
  Input["持续音频与可选视频"] --> Front["一秒单位：前台选择继续听或说"]
  Input --> Memory["Omni 可选长视频记忆"]
  Memory --> Front
  Front --> Speech["生成并播放语音"]
  Front --> Capture["委派时冻结证据"]
  Capture --> Work["后台异步路由与执行"]
  Work --> Return["原会话边界注入结果"]
  Return --> Front
```

## 工程实践

实时语音/多模态服务需围绕首帧延迟与端侧打断阈值调优；以下时序图整理自官方仓库公开链路。

## 源码运行时序图

[固定版本代码归档](../../sources/repos/inclusionai_realtime_venus.md)记录了 Demo 与 Harness 的边界。浏览器 Demo 的纯麦克风模式仍使用 Omni，不能拿来冒充 Audio 检查点。生产验收里建议分别记录用户打断到停播、任务排队到完成、结果到首个实际播放音频，以及过期或取消后的漏播和重复播报。

```mermaid
sequenceDiagram
  participant UI as 浏览器
  participant Host as VenusOmniServingHost
  participant Model as Omni 服务
  participant Work as DelegateHarness
  UI->>Host: 带时间戳的音视频
  Host->>Model: 吸收当前输入
  Model-->>Host: 原始输出含私有委派片段
  Host->>Work: 截断证据并登记任务
  par 前台保持会话
    UI->>Host: 继续收音或提交打断
    Host->>Model: 继续实时处理
  and 后台执行
    Work->>Work: 路由、运行、整理结果
  end
  Work-->>Host: 原会话待交付的结果
  Host->>Model: 在允许边界注入私有结果
  Model-->>Host: 输出语音块
  Host-->>UI: 发送可播放语音
  UI->>Host: 确认语音块实际播完
```

## 实验与评测

| 论文表格 | 作者报告 | 边界 |
|---|---|---|
| 表 2，视频理解 | Omni 在所比在线模型中 8 项有 6 项最高；StreamingBench 70.2、OVO-Bench 64.7、Daily-Omni 81.3 | 不含离线模型的排名；ProactiveVideoQA 与 WorldSense 不领先 |
| 表 3，长视频记忆 | Omni 在 LVOmniBench 60–90 分钟桶从 41.18% 到 47.06% | 同骨干前后对照，不等于全部长视频达到该增幅 |
| 表 6，全双工重叠语音 | Audio 对用户打断响应 75%；简短附和、对别人说话、背景语音下继续说的比例为 97%、88%、86% | 强项是区分场景，打断响应率本身不是表中最高 |
| 表 7，FDB v3 模拟 API | Omni 工具选择 F1 为 86.0%，完整回合 Pass@1 为 43.0%；GPT-Realtime 为 87.6% 和 60.0% | 选对工具与参数、链路均正确是不同指标 |
| 表 8，内部委派集 | Omni / Audio 路由准确率 75.93% / 68.89%；外部能力委派召回率分别 68.33% / 92.22% | 测的是委派决策，不是任务执行或语音交付成功率 |

## 与其他工作对比

与级联 ASR、文本模型、TTS 的交互方式相比，它让模型原生处理听说并行与重叠语音，但保留独立的任务执行框架。与 [Moshi](paper-moshi-speech-text-realtime-dialogue.md) 一起读时，重点比较流式时间单位、打断定义，以及后台结果怎样进入会话，不能把各论文不同基准上的数字直接横比。

## 结论

最有复用价值的是把「持续对话」「后台任务」「确认送达」拆成可分别验收的环节。

- 委派用创建时的证据边界，用户后续改口应走取消或新任务，而不是暗改旧任务的输入。
- 独立记录任务完成和实际播出，避免把后端成功当成用户已听到。
- 用附和与真打断的成对测试评估交互；把成链工具调用的通过率与路由准确率分报。

## 局限与风险

论文的一秒处理单元不是端到端延迟承诺，短事件可能漏掉；真实工具和长期交互的鲁棒性不能由模拟 API 或内部路由集替代。这里评估的是对话前台与任务交接，不是机器人低层控制。未下载大模型权重，也未测 GPU 语音延迟或连接真实任务后端。

## 关联页面

- [人形机器人智能语音交互](../methods/humanoid-voice-interaction.md)
- [机器人智能体 Harness](../methods/robot-agent-harness.md)
- [智能体工具接口](../methods/agent-tool-use-interface.md)

## 参考来源

- [arXiv v3 一手全文归档](../../sources/papers/realtime_venus_arxiv_2609_13814.md)
- [官方代码及权重归档](../../sources/repos/inclusionai_realtime_venus.md)

## 推荐继续阅读

- [Realtime-Venus HTML 原文](https://arxiv.org/html/2609.13814v3)
- [Realtime-Venus-Harness 官方说明](https://github.com/inclusionAI/Realtime-Venus/tree/main/harness)
