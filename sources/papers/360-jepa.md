# 360°-JEPA: Latent Prediction Is All You Need

- **类型：** 论文（arXiv 预印本）
- **版本：** [arXiv:2612.22573v2](https://arxiv.org/abs/2612.22573v2)，2026-12-15 修订，v1 于 2026-12-14 提交
- **全文：** [v2 PDF](https://arxiv.org/pdf/2612.22573v2)
- **论文发布许可：** [arXiv 非独占分发许可](https://arxiv.org/licenses/nonexclusive-distrib/1.0/)
- **署名：** Yao Zhang, Shijie Lian, Bin Yu, Haishan Liu, Changti Wu, Hang Phung, Zheng Hu, Ruoqi Yang, Tao Luo, Kai Hu, Yichao Du, Zhirui Zhang, Zhaoyang Zeng, Yu Wu, Kai Chen。通讯作者为 Yu Wu 和 Kai Chen。Yao Zhang 的署名单位为武汉大学、中关村学院和 DeepCybo，论文注明工作在 DeepCybo 实习期间完成。
- **核对范围：** v2 正文 §1–8、方法图 2–3、主实验和表 2–12，以及附录 A–K 的评测协议、资源计量、基线与消融、跨数据和容量比较、合成退化及 MTPano 续训。
- **通读：** 已完成
- **项目页：** [官方项目页](https://deepcybo-physai.github.io/360-JEPA/) · [项目页归档](../sites/360-jepa.md)
- **代码：** [官方 GitHub](https://github.com/DeepCybo-PhysAI/360-JEPA) · [源码归档](../repos/360-jepa.md)
- **发布材料：** [编码器权重](../models/360-jepa.md) · [PanoEnhance-10K](../datasets/panoenhance-10k.md)

## 原文摘录要点

1. **§3–4，图 2–3。** 在同一光心的球面上，纯旋转映射同一物理射线。论文用此映射在正立教师的 ERP 特征网格上插值，为旋转学生的可见与遮盖位置提供特征监督。
   对 wiki 的映射：[360°-JEPA 方法](../../wiki/entities/paper-360-jepa.md#核心原理)
2. **§5.2–5.3，表 2、3、5。** DINOv3-L 的原型概率目标在旋转分割上更强，连续目标的线性深度准确率更高。V-JEPA 2.1-L 的同旋转对照中，仅把可见位置移到跨坐标监督，即从 33.04 提升至 46.10 旋转 mIoU，全部跨坐标监督得到 46.69。
   对 wiki 的映射：[评测与消融](../../wiki/entities/paper-360-jepa.md#实验与评测)
3. **§5.1.1、附录 A、I.2。** 360RepBench 为冻结骨干配置 14 条评测轨道，恢复轨道使用合成退化的 PanoEnhance-10K。基准把仅用特征的解码与引入原图像素的解码区分开。
   对 wiki 的映射：[评测协议](../../wiki/entities/paper-360-jepa.md#实验与评测)
4. **§7、附录 J–K。** 相机平移、场景运动与新遮挡超出射线映射适用条件。长训有室外域漂移，均匀旋转训练与重力对齐深度先验有取舍。
   对 wiki 的映射：[局限与风险](../../wiki/entities/paper-360-jepa.md#局限与风险)
