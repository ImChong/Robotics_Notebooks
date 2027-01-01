# LLaDA3.0-Live: Listening, Speaking, and Delegating in Real-Time Full Duplex

- **论文：** https://arxiv.org/abs/2612.44721v4
- **全文：** https://arxiv.org/pdf/2612.44721v4 （26 页，2026-12-28 v1，2026-12-31 v4）
- **作者与单位：** Haoxing Chen、Kun Chen、Xueyi Chen 等 38 人，Ant Group 的 Inclusion AI、AntAfu、Venus Team；Haoxing Chen、Zhenzhong Lan、Jianguo Li、Pengcheng Zhu 为 technical leads，作者按姓排序。
- **官方博客：** https://www.inclusion-ai.org/LLaDA-Research/blog/llada3-live/
- **代码：** https://github.com/inclusionAI/LLaDA3.0-Live
- **核对范围：** v4 正文 §1–7、图1–8、表1–10、公式1–5、参考文献目录；公开代码与权重另归档。
- **通读：** 已完成

## 重点证据

- §2.1，Qwen3-Omni AuT 0.6B 音频编码器 8 倍降采样；16kHz 单声道 400ms 块产生5 embeddings；Thinker Ling3.0-tiny 7.9B 参数、1.3B/token 激活、24层 KDA/Gated MLA 3:1，每 MoE 层128专家+1共享、8路+共享激活。Talker 基于 Qwen3-TTS，16 codebooks，12.5Hz。
- §2.2，四种状态 listen/silence/response/backchannel；每400ms继续听，response/backchannel 最多5个可播文本 token。Talker 24kHz 80ms 输出，默认播放提前窗口400ms，取消后丢旧帧；委派标签完整闭合后校验，后台执行与语音并行，结果摘要随后进入。
- §2.3，双流共享权重、AR clean stream、BD masked suffix；块内双向、块间因果；仅 AR 更新跨块缓存。L = L_AR + 0.3 L_BD，B=8。第4预训练阶段加100B token，联合后训，最早错误截断匹配前缀。2.63 vs1.00 TPF（约62%串行 forward 减少）是联合 S3 训练和解码变化对照，不直接等于墙钟加速。
- §3 表1：S0/S1/S2/S3 10B/450B/100B/100B token，合计660B，序列8192→32768。§4 General SFT / full-duplex SFT / RL 对延迟/轮次/质量/委派结果优化。§5 语音预训练约500万小时，中训约11000小时，后训100小时，不是同一份公开数据集。
- 图4，H20-3e、batch1/并发1、360请求/配置、无 SGLang，CUDA Graph 129.34→426.33 文本token/s，TTFT p95 54.97→57.52ms。非音频首响。
- 表8，AA conversational dynamics 94.3/100；Pause .92, turn .97, interruption .91, backchannel .97；GPT-Live .973，Gemini3.8-Live .961。图6 FDB v1.0 turn-taking 730ms，v1.5 interruption stop 600ms（自插语开始）、resume 990ms（自插语结束）；均值，托管 API 扣除网络往返时间，非最坏延迟或机器人急停。
- 表10 FDB v3 与三后台 Qwen3.5-9B / Ling3.3-Flash / DeepSeek4.1-Flash 分别49/53/53% Pass@1；工具选择 F1 89.3/93.4/93.8，参数55.8/60.5/60.3，GPT-Realtime 60% Pass@1、68%参数；表9 半双工 τ-Voice 19.1%、AmphionLive 9B 23.4%。后端条件不可忽略。
- 表6/7，Talker 从合成开始首帧约10ms；Seed TTS CER/WER 1.10/1.56%，Long-TTS 6.70/5.33%，内部400例鲁棒性CER1.67%；方言遵从58.4%，非全面解决。§6.6 GUI 是外接 Agent-Venus，原生 LLaDA-Dive 是未来规划，语音视觉联合控制/实体机器人未验证。

## Wiki

- [LLaDA3.0-Live](../../wiki/entities/paper-llada3-live.md)
