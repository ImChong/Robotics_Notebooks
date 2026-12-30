# Haoru Xue：Ora 架构趋同与 LLM 社区优化（2026-12-22）

- **作者：** Haoru Xue（@HaoruXue）
- **原文：** [X 原帖](https://x.com/HaoruXue/status/2135411290185347467)，2026-12-22 16:25 UTC。
- **引用对象：** [liang su 原帖](https://x.com/liangsu325045/status/2135143829330334118)，2026-12-21 22:42 UTC，链接至 [FlashRT Thor 原始文档](https://github.com/flashrt-project/FlashRT/blob/49eb12c8d75edc12bad659555a7efb5fce501c29/docs/ora_thor_sm110.md)。
- **通读：** 已完成
- **核对范围：** 两条原始 X URL 及 twitter.com 入口直接读取失败；公开 [Haoru Xue 原帖镜像](https://www.nitter.cf/HaoruXue/status/2135411290185347467) 与 [liang su 引用帖镜像](https://www.nitter.cf/liangsu325045/status/2135143829330334118) 展示作者、日期、完整短帖及引文，通过作者主页流的日期链接取到精确 status ID；未能在 X 站内直接验证，也未播放原视频。此处将镜像中的作者原话翻译概述，不把镜像站当作作者官方项目页。后续技术数据以公开固定源码文档交叉核查。
- **对应节点：** [Amazon FAR Ora](../../wiki/entities/amazon-far-ora-roma.md)。

## 原帖要旨

作者感叹社区专家先做了模型基础设施优化，并把 Ora 与 LLM 架构趋同的价值归结为机器人研究可借助整个 LLM 社区的工程成果。此条是一句观点，未给出新训练结构、消融、真机任务数或独立性能数据。

它引用的社区开发者短帖声称视觉、推理和动作链在 Jetson AGX Thor 借助 FlashRT 端侧运行，动作请求 p50 为 164 ms，接近五步动作块的 167 ms 时窗。**此处的数来自被引用帖，不是 Haoru Xue 独立报告的结果。** 公开技术文档进一步提供 p95、p99、队列迟到数量；其中 59/60 块迟到，不能把单个中位数宣传成持续满足实时控制。

## 一手技术补充

Ora 官方仓库 2026-12-29 固定提交的 README 已列 FlashRT 为第三后端，官方链接及源码、公开结果边界见[源码归档](../repos/amazon-far-ora-flashrt-20261230.md)。这为作者观点提供实际工程例证，但不证明任意 LLM 内核或训练方案均可直接迁移，也不表示所有机器人任务已有真机成功率。
