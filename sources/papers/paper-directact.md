# DirectAct: Action Experts Can Just Predict the Action Chunk without Denoising

- **原文：** [作者发布](https://arxiv.org/abs/2612.29037v1) · [PDF](https://arxiv.org/pdf/2612.29037v1)。
- **核对范围：** arXiv v1。28 页，正文 §1–6、附录 A–D；核对图注、真机协议、延迟表及多路径逐任务结果。
- **通读：** 已完成
- **复现边界：** 演示中同一状态兼容互冲路线时，直接回归可能落到两条路线中间；需分清多样性来自场景可见差别还是同一观测的多种正确动作。 未运行外部代码或模型。
- [固定版本的源码入口](https://github.com/iPPLab/DirectAct/blob/f3400b1df565317c80d5a2f8969bb083652d1e9c/scripts/infer.py)（静态核对，未执行）

- **正文核对补记：** 直接预测器沿用动作专家，把投影后的动作内容置零、时间条件固定为 0（保留位置编码），用归一化示范动作块训练。RoboTwin 上把原来训练好的流匹配策略直接改成一步只有 79.06%，重新训练的 DirectAct 为 91.03%，十步流匹配为 91.26%。Franka 真机为 88.5% 对 89.5%，其中插圆柱为 41/50 对 50/50；30 Hz 是动作指令刷新。表 7 实测真机计算链路的专家/整策略约 5.06/44.90 ms，不含感知到电机全链路。

- **发布文件补核（2026-12-21）：** [模型卡](https://huggingface.co/ipplab/DirectAct)、[LIBERO Huber 配置](https://huggingface.co/ipplab/DirectAct/blob/main/libero/directact/huber/config.json)、[归一化统计](https://huggingface.co/ipplab/DirectAct/blob/main/normalization/libero.json)、[模型条款](https://huggingface.co/ipplab/DirectAct/blob/main/LICENSE.md) 与 [多路线数据文件树](https://huggingface.co/datasets/ipplab/DirectAct-MultiRoute/tree/main)。未下载参数或检查分片完整性，未运行推理。
