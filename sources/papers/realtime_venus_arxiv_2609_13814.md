# Realtime-Venus: A full-duplex interaction system with asynchronous delegation

- **类型：** paper（arXiv 预印本）
- **作者与机构：** 蚂蚁集团 Venus Team、清华大学；核心贡献者以原文贡献附录为准。
- **版本：** arXiv:2609.13814v3，2026-09-23
- **原文：** [版本记录](https://arxiv.org/abs/2609.13814v3) · [PDF](https://arxiv.org/pdf/2609.13814v3) · [HTML](https://arxiv.org/html/2609.13814v3)
- **核对范围：** 29 页 PDF，正文 §1–8、表 2–8、参考文献及贡献与训练样例附录。开放状态独立核对作者仓库和模型卡。
- **通读：** 已完成

## 核心证据

1. **双循环与时间对齐（§3–4）：** 两个分别训练的 9B 模型构成不同的前台选项。音频与可选视频、听说决策和异步结果共享有序时间线。**对 wiki 的映射：** [Realtime-Venus](../../wiki/entities/paper-realtime-venus.md#核心原理)。
2. **结果不等于送达（§5–6）：** 委派私有片段开头固定上下文边界，闭合后登记；后台结果经原会话择机播报，语音完成还要收到播放确认。训练数据包含重叠语音和委派样例。**对 wiki 的映射：** [机器人 Agent Harness](../../wiki/methods/robot-agent-harness.md)。
3. **区分评测（§7，表 2–8）：** 在线/离线视频基线分组；长视频记忆有同骨干对照；重叠语音、模拟 API 完整回合和内部委派决策是不同评测。Omni 在内部集总体路由准确率较高，Audio 对外部技能请求召回率较高但易过度委派。**对 wiki 的映射：** [实验与评测](../../wiki/entities/paper-realtime-venus.md#实验与评测)。

## 官方工件

[作者 GitHub](https://github.com/inclusionAI/Realtime-Venus) · [作者 Hugging Face 模型卡](https://huggingface.co/inclusionAI/Realtime-Venus) · [版本与验证归档](../repos/inclusionai_realtime_venus.md)。
