# Motion World Models 官方项目页

- **原文：** https://lostxine.github.io/MWMs/
- **论文：** https://arxiv.org/abs/2612.41448v1
- **代码：** https://github.com/LostXine/MWMs
- **权重：** https://huggingface.co/variante/MWMs-CALVIN
- **核对日期：** 2026-12-27
- **核对范围：** 官方页可访问正文、架构、主结果、消融、延迟曲线和演示说明；未逐帧观看每个视频。
- **通读：** 已完成
- **发布边界：** 训练和 CALVIN 评估代码及三种 CALVIN 权重已有实际链接，真机录屏并不等同真机 SDK、训练数据和真实任务权重发布。展示里的 RGB/motion/depth 预测是离线 16 次 denoise 可视化，实际策略单次 DiT 前向。
- **测量协议差异：** 网站另外列出 MWMs（非原文 Plus 表）缓存文本 92.48ms/plan eager、54.17 CUDA graph；每次编码文本 134.95 /95.03ms；网站注明 max allocated GPU memory across modes、同合成输入测量。原文 Table 4 的 Plus 97/136.5ms 与项目网页另行结果分开列出，不替换原文。源码 README 的 live benchmark 也区分 eager/graph，要求预测 17 步数值对齐后计时。
- **归档映射：** [论文](../papers/motion-world-models-arxiv-2612-41448.md) · [源码](../repos/motion-world-models.md) · [模型](../models/motion-world-models-calvin.md) · [实体](../../wiki/entities/paper-motion-world-models.md)。
