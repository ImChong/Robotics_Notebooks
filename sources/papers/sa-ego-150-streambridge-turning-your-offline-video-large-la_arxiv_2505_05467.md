# StreamBridge

- **类型：** 论文原文
- **PDF：** <https://arxiv.org/pdf/2505.05467v2>

- **通读：** 已完成

- **核对范围：** 通读第 1–6 节、表 1–6 与附录 A–I，涵盖训练数据、完整基准、局限和历史压缩伪代码

## 原文核对

- 旧轮次按帧池化，保留近期视觉细节和文本。表 1 的 Qwen2-VL-7B 在两个基准的实时题子集上，原始单轮为 55.98/69.04，接入流式记忆后的多轮为 63.35/72.01，加入 Stream-IT 微调后以 1 FPS 得 71.30/77.04。
- 对应条目：[StreamBridge](../../wiki/entities/paper-sa-ego-150-streambridge-turning-your-offline-video-large-la.md)
