# Internalizing Sensorimotor Foresight Without Goal Images: Brain-Inspired Goal-Free Predictive JEPA Approaches Calibrated Visual Subgoal Ceilings

- **类型：** 论文 / arXiv 预印本
- **原文：** <https://arxiv.org/abs/2612.24257v1>；[PDF](https://arxiv.org/pdf/2612.24257v1)
- **作者：** Tim Yu、Lin Xuhan、Senhua Zhu、Siyuan Nong、Pengcheng Yu
- **机构：** 具脑磐石（EBKernel Technologies）类脑具身智能实验室
- **版本：** v1，2026-12-15
- **核验日期：** 2026-12-25
- **核对范围：** v1 PDF 11 页，§I–VI、图1–3、表 I–II、参考文献与附录 A–C（参数树、配对、跨设备漂移、采集 ID 重叠和历史消融）；未找到官方训练或部署代码/权重，未复现。
- **通读：** 已完成
- **知识节点：** [Foresight-JEPA](../../wiki/entities/paper-ebkernel-foresight-jepa.md)

## 原文要点

- π0.5 所有 stage-conditioned 路径接收基准给出的当前 stage 文本；goal-free 的含义是不提供目标图片和查找表，不是无需阶段信息。
- 16个可学习查询用训练期间未来 t+10 的冻结 V-JEPA 2-AC latent 监督；推理丢弃 teacher/decoder 但保留查询（新增32,768个在线参数）。每10步动作块单 GPU 54.44ms p50，非电机控制频率。
- RoboMemArena 24项、2400配对初态，943/2400=39.29% 对 Stage-Text 819/2400=34.12%；同设备 1440 对差 +7.71pp。RGB-L2 oracle 41.83%，故 39.29/41.83≈93.9%，不是93.9%任务成功。
- Raw RGB 32.25→L2 41.83%，几乎解释可见目标自编码 42.88 的全部优势；明确单训练 seed 和采集 ID 重叠，缺少真机验证与自主阶段选择。
