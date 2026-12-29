# MiniSkydive: Exploring Open-Source Full-Duplex Agents for Real-Time Computer Use and Interaction

- **原文：** [arXiv:2612.35593v1](https://arxiv.org/abs/2612.35593v1) · [PDF](https://arxiv.org/pdf/2612.35593v1)，2026-12-21。
- **作者：** Chang Nie、Xiaoyu Liu、Yuhao Ji、Shaoqi Dong、Yuxuan Du、Chaoyou Fu；南京大学 MiG Team。
- **核对范围：** v1 26页，§1–6、全部参考文献、附录A–F、13任务卡、表1–11、图1–7及提示词1–5；另核对项目、固定仓库、配置与关键运行时。
- **通读：** 已完成

## 核读要点
- 同一VLM切换低延迟禁推理System 1及低effort后验System 2，动作逐行解码即执行、不等完整语音；新语音取消待执行命令，不保证回滚已完成动作。固定提示/目标、过滤silent tick、淘汰旧图不丢原历史；按需按时段检索原始日志与均匀抽帧。论文统一baseline为DeepSeek-V4.1-Flash，Silero VAD阈值.5、300ms语音后250ms partial；Qwen3-ASR-1.7B H800每段45ms；Arena轮询85ms、桌面active120ms idle600ms、OmniInteract 1fps。
- OSWorld-Verified 360 Ubuntu任务、1920×1080、30步预算，平均得分47.5%、严格成功47.2%、16.8步 vs 同底座传统47.2/46.7/20.6。与Freefall差28.1百分点（不是相对增长）。30步全体与20任务耗时子集分开：后者75% vs75%、10.1 vs15.9步，p50/pmean首动作806/829 vs2702/4223ms，墙钟109.2 vs142.7s；系统2触发74.3%，约三分之一发现GUI错误。
- Arena13任务5类、英语预合成音轨、1280×800确定性不暂停时钟、0–1000程序评分；453.0 vs Open-Skydive226.8（+226.2点=22.62%满分尺度）、闭源Skydive814.7。Robot浏览器MuJoCo五自由度机械臂分拣456 vs311是游戏评分，不是实际机器人任务率；非真实硬件。
- OmniInteract250视频，Global IA-QTF1 .4940 vs Open-Skydive .4911；NCCS .5309 vs .1107，首输出token865ms，文本对齐评分，不等于TTS或物理执行端到端（可选TTS额外100–150ms）。没有System 2则OSWorld 21.7%，没有共享上下文Arena267.7，没有记忆280.8。W=16默认、W=32多43.9% prompt token；禁silent过滤Global .5468虚高但1QnA .0197 vs .0379，召回降低。Qwen3-Omni接入框架Global .365→.359、NCCS .074→.423，非全部改善。
- 限制：Calc公式需要前置推理；高频反射与后台推理竞争；ASR丢非语音节奏；持续无提示指导低分。论文 benchmark 关闭shell/overlay及词汇捷径，不等于当前桌面产品默认行为。参见源码归档。

[知识页](../../wiki/entities/paper-miniskydive.md)
