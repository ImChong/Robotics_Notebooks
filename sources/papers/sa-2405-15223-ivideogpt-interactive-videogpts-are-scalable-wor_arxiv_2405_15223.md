# iVideoGPT

- **类型：** 论文原文
- **arXiv 与版本：** <https://arxiv.org/abs/2405.15223v3>
- **PDF：** <https://arxiv.org/pdf/2405.15223v3>

- **通读：** 已完成
- **核对范围：** 通读 arXiv:2405.15223v3 正文第 1–6 节、表 1–8、算法 1 与附录 A–E

## 原文核对

- 表 1 的 BAIR 64×64 预测 FVD 由无动作条件的 75.0 降至有动作条件的 60.8。附录 A.3 的 PSNR、SSIM 与 LPIPS 取每个视频 100 次采样中的最佳结果，FVD 使用全部样本。VP2 滑门任务的接触细节仍受分辨率限制。
- iVideoGPT 用上下文帧的高信息量编码和后续帧的紧凑编码降低 token 开销，再自回归生成后续视觉。表 1 的预测结果按三次运行统计。
- 对应条目：[iVideoGPT](../../wiki/entities/paper-sa-2405-15223-ivideogpt-interactive-videogpts-are-scalable-wor.md)
- 源码运行入口：[thuml-ivideogpt](../repos/thuml-ivideogpt.md)。
