# MiniCPM-o 5.5 官方技术文档

- **类型：** site / 模型发布技术资料
- **机构：** 清华大学 THUNLP、面壁智能（ModelBest / OpenBMB）
- **日期：** 2026-12-29；API 发布 2026-12-23；核读 2026-12-31
- **原文：** <https://openbmb.cn/docs/en/models/minicpm-o/minicpm-o-5.5>
- **项目页：** <https://openbmb.cn/en/model/minicpm-o-5-5>（可返回页面壳，正文未从发布站静态 HTML 获取；模型卡备用域名503；以同作者独立模型文档、固定官方 README 与下列指南为主）
- **代码：** <https://github.com/OpenBMB/MiniCPM-o>
- **核对范围：** 当前官方 5.5 Overview 全文、仓库固定 d2fd600330ccad3a72356a5506fd7ee11b8035d8 的 README、模型指南、DuFlex、Transformers、vLLM、OmniLiveAct 全文、HF 模型卡以及官方联合技术文章；读取当前 5.5 发布材料而非旧 4.5 技术报告。未查到独立的 5.5 arXiv 论文。
- **通读：** 已完成

## 原始资料定位

- [固定模型指南](https://github.com/OpenBMB/MiniCPM-o/blob/d2fd600330ccad3a72356a5506fd7ee11b8035d8/docs/minicpm_o5dot5_en.md)：全双工工具调用、开源权重、端侧与服务框架；评测区分交互和基础能力。
- [DuFlex](https://github.com/OpenBMB/MiniCPM-o/blob/d2fd600330ccad3a72356a5506fd7ee11b8035d8/docs/DuFlex_en.md)：上下文、角色/规则与工具扩展三个可定制部分。
- [Transformers](https://github.com/OpenBMB/MiniCPM-o/blob/d2fd600330ccad3a72356a5506fd7ee11b8035d8/docs/minicpm_o5dot5/transformers.md)：FC duplex 一秒单元、音频/视觉与工具返回，半双工、加速及 TP/EP 示例。
- [vLLM](https://github.com/OpenBMB/MiniCPM-o/blob/d2fd600330ccad3a72356a5506fd7ee11b8035d8/docs/minicpm_o5dot5/vllm.md)：1 H100 普通 chat、2 H100 realtime，语音打断回执和工具结果 call ID。
- [OmniLiveAct](https://github.com/OpenBMB/MiniCPM-o/blob/d2fd600330ccad3a72356a5506fd7ee11b8035d8/docs/OmniLiveAct.md)：100任务、135工具、1FPS与16kHz输入、三次运行；单事件±2s、严格工具名和参数语义4/5。当前35.0% Task、40.2% Action；基线最高6.3% Task。文档宣称评测 harness 位置，但固定树缺目录。
- [vLLM-Omni 与 OpenBMB 联合技术文章（2026-12-29）](https://vllm-project.github.io/2026/12/29/minicpm-o-5-5.html)：具体 720p frame 66视觉+音频10位置，spoken/non-spoken、跨单元工具调用和结果接收、24kHz语音、KV计量，早期评测和部署时点与当前发布材料不同。
- [MiniCPM-o 4.5 技术报告](https://arxiv.org/abs/2604.27393) 仅为前代引用，不作为 5.5 论文本体。

## 对 wiki 的映射

- [MiniCPM-o 5.5](../../wiki/entities/minicpm-o-5-5.md)
- [源码归档](../repos/openbmb-minicpm-o-5-5.md)
- [模型归档](../models/minicpm-o-5-5.md)

本文件记录发布资料定位与必要事实，非整篇复制；定量结果为发布团队报告。
