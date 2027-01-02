---
type: entity
project_id: omnirua
arxiv: "2612.45239"
project: https://boss-server-ops.github.io/OmniRUA-Page/
code: https://github.com/boss-server-ops/OmniRUA
tags: [paper, rua, full-duplex, speech, early-exit, kv-cache, robot-control]
status: complete
updated: 2027-01-02
summary: "以 Qwen3.5 混合骨干实现原生语音、视觉早退出与分层记忆；单5090真机六任务167/180，57–85ms 为音频块就绪后停止指令，不是物理停车。"
original: ../../sources/papers/omnirua_arxiv_2612_45239.md
sources:
  - ../../sources/papers/omnirua_arxiv_2612_45239.md
related:
  - ../methods/robot-agent-harness.md
  - ../methods/ai-model-serving-inference.md
  - ./paper-fast-rua.md
authors:
  - "Yixiang Zhu"
  - "Chenxi Xu"
  - "Jiangtao Xu"
  - "Yonghan Jiang"
  - "Ruilong Wu"
  - "Yusong Hu"
  - "Xinyu Chen"
---

# OmniRUA：单模型连续感知与全双工机器人智能体

[论文](https://arxiv.org/abs/2612.45239) · [项目页](https://boss-server-ops.github.io/OmniRUA-Page/) · [代码](https://github.com/boss-server-ops/OmniRUA) · [9B](https://huggingface.co/heart666888/OmniRUA-9B) · [27B](https://huggingface.co/heart666888/OmniRUA-27B)

> 署名核对（2027-01-02）：[arXiv:2612.45239v1 作者元数据](https://arxiv.org/abs/2612.45239v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

同一个混合视觉语言模型同时做高频视觉监控、原生语音中断与按需完整推理，利用早退出及有界记忆缩短控制任务等待，而不是另接独立 ASR 和监控模型。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| RUA | Robot-Use Agent | 使用机器人技能的智能体 |
| CTC | Connectionist Temporal Classification | 不对齐音频序列与词汇监督 |
| LoRA | Low-Rank Adaptation | 低秩适配 |
| KV | Key-Value | 注意力缓存 |
| ASR | Automatic Speech Recognition | 语音识别 |
| SSE | Server-Sent Events | 流式事件 |
| FPR | False Positive Rate | 假阳性率 |

## 为什么重要

物理世界不会停在一次模型请求开始的时刻。机器人行动中遇到滑落或人的新指令时，及时监测、叫停执行与重规划是不同时间尺度，不能只靠模型生成质量或语音转写准确率。

## 核心机制

- Qwen3.5 9B（32层）/27B（64层），每四层3个定长 Gated DeltaNet recurrent 及一层 full attention。RGB、16kHz音频和活动技能/进度/末端/抓取状态共同输入。
- 648M Qwen3-Omni audio encoder，0.5s音频块、12.5Hz特征；4层 Transformer CTC 桥对齐冻结词表的 soft token 期望 + 声学残差，非 blank 概率>0.15保留。上8层 encoder 与 rank64 LoRA（α128）学习，纯图文关闭 adapter；同初态执行路径在精确算术下不变。
- 中层早退出 L20/32 或 L32/64，上一帧与首帧的 top-8 patch 差异进入残差分类器（3H→512→4，分别 Silent/Speak/Preempt/Act），监控不选Act。视觉连续两次，语音一块即可。论文主阈值语音0.5/视觉0.7，27B部分评测使用0.5。普通帧 use_cache=False；仅保留前缀低层状态和中间激活，论文独立实验用后台 CUDA stream 计算上层 KV及 DeltaNet conv/recurrent 状态，并在深推理前同步。
- 固定前缀预算 B256+每帧128×W（W8→1280、W2→512）；回滚还原语音已播放边界，不等于撤回已经发生的机械动作。代码的简化 ledger 以消息条数/字符长度估计 KV，并将未播文本固定截为18字符+标记，不是通用精确 token 播放边界回退。

```mermaid
flowchart LR
  I["RGB / 感觉历史"] --> E["冻结视觉与中层监控"]
  A["16kHz 音频块"] --> B["两层 gate + CTC 软词汇 / 残差"]
  B --> E
  E -->|routine| F["丢弃普通帧"]
  E -->|preempt| H["停止指令"]
  E -->|需要重规划| D["完整推理"]
  M["固定预算上下文 / 先前任务"] --> D
  D --> P["技能或控制程序"]
  P --> R["独立本体执行器"]
  R --> I
```

## 源码运行时序图

固定仓库中的实际 API 实现是分阶段 SSE 与受锁串行的推理；异步真实 KV backfill 在实验审计路径单独验证。

```mermaid
sequenceDiagram
  participant C as RobotAdapter caller
  participant S as session_turn_stream
  participant E as UniDuplexEngine
  C->>S: wav_b64 and image
  S->>E: fast audio gate
  E-->>C: fast_gate event
  S->>E: semantic gate using cached features
  E-->>C: gate event
  opt preempt
    C->>C: cancel execution / send halt command
  end
  S->>E: optional Gear-2
  E-->>C: reply and done
  C->>C: verify actual motion state before resume
```

## 评测与对比

论文最新 v1 主结果（作者报告）：

- 44条英语命令10dB内容词 macro-F1：9B97.18%、27B99.85%，不是动作成功率；后者比同27B外接 Whisper/Qwen-ASR 的72.40/86.13多27.45/13.72个百分点。干净听写仍不如专用 ASR，9B Xiangqi 全深生成聊天误停1/16，即6.25%；声学 gate 192/192通过，语义早退出189/192与183/192不能混为100%。
- B200 8K前缀前景：9B191.1→50.2ms（3.81×）、27B556.2→96.8ms（5.75×），不包含后台计算；短128–1024前缀27B反而0.92–0.99×，密集保留无空闲等待最长83.7ms。BF16 logit diff 非普遍 bit-exact，需相同初态及状态。
- 1,328帧估算 KV+rec 27B由10,787.75MB到227.75MB，9B 89.5MB；27B加快照/缓冲385.5MB，不是全模型显存。模型9B总20.2GB/27B BF16 54.23GB；混合 W8前32层+W4后32层约23.4GB，纯4bit语义早退出可能失效。
- LIBERO-Live：9B 20Hz突变召回90% (18/20) vs 2Hz71.4% (15/21)，任务 SR8.3% vs 12.5%；27B W8/W4 SR41.7%但纯视觉召回15%。RUABench Dyn-17三种子所有系统满任务SR均0；9B 2Hz全深3.84分→10Hz早退出5.84分。单种子深度×频率对照：125.3ms全深超过100ms预算，2Hz分4.47→10Hz2.06；68.6ms早退出3.18→5.88。监控频率不是电机频率，不能把前进分数当成功。

| Piper真机六项 | 成功/30 | halt cmd（代表性演示，ms） |
|---|---:|---:|
| Barista | 27 | 64.5 |
| Coffee Scoop | 28 | 57–73 |
| 5-Block Rule Switch | 26 | 72 |
| Dishwasher | 29 | 84.8 |
| Xiangqi | 27 | 72.3 |
| Dual-Drawer Memory | 30 | 73.4 |

总167/180（92.8%），单RTX5090 BF16 9B监控27–35Hz、重规划0.31–1.07s。停止从0.5s音频块就绪计，未包含捕获、网络/排队及物理制动全过程；零误停止来自六个代表演示而非180试次总统计。B200同期试验50次、1280 token 前缀，首重规划token P50/P95为92.92/130.71ms（9B）和166.42/200.24ms（27B）。

## 工程实践

- 固定版本 engine 的 /visual_shadow 仅做浅层（use_cache=False），/visual_zeroshot_check 同一请求在锁内同步跑余层；session SSE fast_gate→gate→reply→done，复用音频特征，GPU forward由RLock串行。独立实验才有两流KV、状态续接和同步审计；不能据演示断言在线服务无排队或全天持续27–35Hz。
- HF 9B 20.909GB/27B 57.125GB 文件总量，模型卡 v4 heads SHA前缀分别 bb8d863e/d288df56，与旧部署文档096ef566/c4d94fdd不同；固定HF LFS 元数据与当前模型卡相符，未下载大权重。从8GB显存不能直接运行9B BF16（即使4bit，论文总9.71GB）。
- 仓库实验 CPU verifier 10个区块全部通过，但它对照较早 JSON：9B/27B clean WER11.25/8.26、并发111.79/196.13ms，与 v1正文7.74/6.88和92.92/166.42不同，不能称复现最新表1/8。34 Python AST、两个无硬件 mock/dry-run、3项内存原模块断言通过。未运行 GPU、语音实时识别或真实机器人。
- 真机适配器必须实现取图/遥测、停止、清停止和可中断执行；不能将模型输出当成独立安全认证，恢复必须以实际本体状态和独立安全约束为前提。TTS是外部模块。

## 局限与风险

公开部署实例没有特定机械臂完整驱动与训练管线；实验依赖外部语音评估数据、仿真器和GPU。训练约2100h，附录区分9B累计4155h重复训练口径，模型卡 v4 部分又是26命令子集，不直接等同44条正式报告。低端量化使AST更好但动作遗漏和目标一致性变差；没有可靠的高动态接触或独立安全验收。停止指令、物理停稳、停止后恢复、最终任务完成必须分别验收。

## 论文结论

按需深度、有界历史与原生音频可在单 GPU 上提升连续反应能力，但响应及时不保证物理安全或任务成功，且论文系统与公开简化 server 的缓存实现必须区分。

## 关联页面

- [机器人智能体 Harness](../methods/robot-agent-harness.md)
- [AI 推理服务](../methods/ai-model-serving-inference.md)
- [Fast-RUA](./paper-fast-rua.md)
- [Agentic Robotics 纵深路线](../../roadmap/depth-agentic-robotics.md)

## 参考来源

- [原文及固定代码/模型审计](../../sources/papers/omnirua_arxiv_2612_45239.md)

## 推荐继续阅读

- [原文附录](https://arxiv.org/pdf/2612.45239v1#page=12)：对比纯视觉/语音判据、时间预算及量化。
