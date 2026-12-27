# Motion World Models for Robot Control

- **原文：** [arXiv:2612.41448v1](https://arxiv.org/abs/2612.41448v1) · [HTML](https://arxiv.org/html/2612.41448v1) · [PDF](https://arxiv.org/pdf/2612.41448v1)
- **机构：** 石溪大学（Stony Brook University）
- **作者：** Xiang Li、Yichi Zhang、Kanchana Ranasinghe、Ryan Burgert、Michael S. Ryoo。
- **提交：** 2026-12-24 UTC，v1。
- **项目主页：** https://lostxine.github.io/MWMs/
- **代码：** https://github.com/LostXine/MWMs
- **权重：** https://huggingface.co/variante/MWMs-CALVIN
- **核对范围：** arXiv v1 HTML 正文 §1–6、附录 A–D（真机数据/逐试验结果、CALVIN 参数/消融/设计搜索、预测评价、原始分种子结果）、表 1–9 与 S1–S19、图 1–8 与 S1–S6 图注及可提取文本；未逐篇核验参考文献或逐帧观看影片。2026-12-27 复核官网与固定代码、权重卡。
- **通读：** 已完成

1. §3：Wan2.2-TI2V-5B 并不添加多模态分支，固定网格把相机各 RGB、RAFT 光流 HSV 与逐帧归一化相对深度平铺。仅观测首帧 RGB，其他模态是未来监督，不要求部署端深度传感器或在线光流/深度网络。阶段一以 LoRA 适配视频预测，阶段二联合训练 LoRA 和 Action Expert，以交叉熵离散动作监督，不保留视频损失。推理只用 DiT 内部特征一次前向，演示图 16 次去噪的预测是离线可视化。
2. 附录 B.1：CALVIN 的观测为静态/腕部 RGB 各 128×128 和 15D 状态、文本；2×3 网格 256×384，DiT 最后一块（29）读取 5×96×3072 特征；6 层宽 768 的动作专家把 17×7 动作各维离散为 256 bins；先执行 12 步重新观测。MWMs-Plus 使用 32 扩到 64 rank、四频带状态 Fourier、新采样未来 latent 噪声、双视角 shift 一致性；与时序历史、额外视频 loss、frame-causal 对照不显著受益。动作头训练 20,000 更新，Plus 的 LR schedule 按 40,000 步设定不等于实际训练了 40,000 步。
3. 主表 1：CALVIN ABC→D 1,000 组 5 条连续任务，最佳 checkpoint MWMs 4.625、Plus 4.743；并非三随机种子均值（附表 S16 Plus step 16k 为 4.692±0.059），相同 checkpoint RTX5090 为 4.721；完整 5 任务成功率 88.5% 与平均链长度不是同指标。额外机器人/人类视频数据未参与该训练，但基座视频预训练存在。
4. 表 2/3：三种子最低验证 MSE checkpoint 均值，RGB-only 联合训练 4.353、RGB-only 填充后 4.403、RGB+motion+depth 4.528；仅训练完整多模态头 3.517。L1 3.705、动作扩散 4.199、离散分类 4.528。动作 horizon sweep 6→12→17 执行步时为 4.429→4.743→4.680，不存在越高频越优的普遍结论。
5. 原文表 4 RTX5090 人工 CALVIN 输入：缓存文本 97.0ms/plan、10.85GiB；实时文本 136.5ms、21.43GiB；除以 12 的 8.1/11.4ms 是有效每动作摊销，不是从传感器到下一次反馈的闭环时延；项目页另列 CUDA graph 结果、代码 README 有单独更长测量协议，不混入论文原始表。
6. 表 5–8 / 附录 A：xArm7 与双 Galaxea A1X 真机各任务每策略十试验；装水果直到首次失败，RGB WM 17/50、MWMs 33/50，整串 0/10→4/10；排水果 2cm 内 28/50→32/50，π0.5 为 29/50 但平均误差更低（3.87 vs 4.74cm）、整串 2/10 vs 0/10；锅上炉灶自动评分三者 RGB WM 0/10、MWM 3/10、π0.5 1/10。实际 15Hz 动作，A1X 插值至 200Hz。示范为脚本采集，不是由模型零样本完成，CALVIN 权重公开不意味着这几项真机权重开放。
7. 表 9 / 附录 C：CALVIN/DROID 验证上 multimodal DreamSim 降低；光流 PSNR 衡量规范化图像，不是绝对像素位移，深度 PSNR 也非米制深度/三维几何误差。DROID 只在单独预测实验使用，不是 CALVIN 策略训练数据。模型设计包含作者监督下 Claude Code 等搜索辅助，最终结论以完整预算三种子对照为准。

- **工程与开放状态：** [项目页](../sites/motion-world-models.md) · [源码](../repos/motion-world-models.md) · [模型](../models/motion-world-models-calvin.md)。本次未实际跑模型或机器人。
- **对 wiki 的映射：** [Motion World Models 实体](../../wiki/entities/paper-motion-world-models.md)
