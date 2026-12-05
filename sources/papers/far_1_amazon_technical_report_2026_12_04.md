# FAR-1: a robotics-native omni-model

- **作者：** FAR Technical Staff（Amazon Frontier AI & Robotics）。
- **版本：** 2026-12-04 官方技术报告，61 页；PDF SHA-256：`b8bb1cf7d9068bbaa95ff80b1451a6636b9c0f888fd42ee759f81459ad6bf55d`。
- **原文：** [官方 PDF](https://far.amazon/FAR_1_tech_report.pdf) · [官方发布博客](https://far.amazon/blog/far-1-base/)。
- **核对范围：** §1–5、附录 A–D；交叉对照模式、感知及 VLM 基准、动作条件的未来帧展示、缩放及离散表示消融、各基准评估协议。
- **通读：** 已完成

- §2–3：快速视觉路径跳过核心 Transformer；自回归路径在分模态的离散序列上运行。核心 Transformer 60B；全套约 62B 参数。
- §4：读感知、具身问答与定位时应标明推理模式、题集版本和工具预算；未来帧示例不是动作闭环成功率。
- §5：闭环移动、导航、操作的系统性评价留待后续；生产披露见 [发布博客归档](../blogs/amazon_far_1_base.md)。
- 报告脚注的 [评测复核标签仓](../repos/far-1-cleaned-benchmarks.md) 不是 FAR-1 的模型实现。
- **映射：** [FAR-1](../../wiki/entities/paper-amazon-far-1.md)。
