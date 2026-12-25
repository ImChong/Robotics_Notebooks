# Jalapeño’s first results show industry-leading speed and efficiency in AI inference

- **类型：** 作者原始资料
- **链接：** <https://openai.com/index/jalapeno-first-results/>
- **发布：** 2026-08-25，OpenAI
- **核验日期：** 2026-12-25
- **通读：** 已完成
- **核对范围：** 官方正文全节、Appendix 六个小节、网页内嵌12张 Vega-Lite 图的原始数值（3总览 + 6附录 interactivity/效率图 + 3端到端 latency 图），各对比基线、名义token长度、TDP及部署计划均核对。

## 关键事实与边界

- 对比 InferenceX nominal 8k/1k STP，GPT-OSS 120B 基线 GB200 1200W，DeepSeek R1 MXFP4 670B、Kimi K2.5 MXFP4 1T 基线 GB300 1400W；Jalapeño package TDP 700W，作者实测这些工作负载持续功耗≤550W，但图均按各芯片标称 TDP 归一化而非实测机柜电表。
- Appendix GPT-OSS peak mixed TPS/kW 85,448 vs44,960；min E2E 1.03 vs1.80s；min TBT 0.69 vs1.87ms；匹配既有最快535.28 tok/s/user 的 aggregate mixed TPS/kW 22,935 vs427（53.7×）。
- DeepSeek R1 19,641/11,781；1.65/5.99s；1.43/5.90ms；匹配169.41 tok/s/user 时12,258/118（作者104.3×，柱图整数四舍五入），不是峰值吞吐。Kimi K2.5 18,195/11,862；1.56/5.31s；1.44/5.48ms；匹配182.46 tok/s/user 时 6744/120（56.1×）。
- 图数据微小口径差异：Kimi 的散点 interactivity/efficiency 曲线有 Jalapeño 首点18,238.64 mixed/kW，而正文与 peak summary bar 使用18,195；最小E2E曲线首点1.56756s，摘要1.56s。本文保持各原报告口径，不强行四舍五入重算或推断未说明的取点逻辑。
- 文章称9个月从初始设计至 tapeout；用Codex/GPT-Astra 两个月适配三种开权重模型；GPT-OSS 部分 attention/MoE kernel 1.5–1.8×，不代表完整模型。公开文无 RTL、driver、SDK 或复现包；2026-08 文章说计划年底部署，目前只确认该文章日期已存在实测 silicon bring-up，不宣称当前量产或市场可购买。

## 知识节点

- [对应独立详情](../../wiki/entities/openai-jalapeno.md)
