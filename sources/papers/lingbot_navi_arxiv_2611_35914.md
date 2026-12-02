# Scene-aware Navigation with Spatial Memory（LingBot-Navi）

- **类型：** paper
- **机构：** 蚂蚁集团（Ant Group / Robbyant）
- **版本：** arXiv:2611.35914v1，2026-11-26
- **链接：** [摘要](https://arxiv.org/abs/2611.35914v1) · [PDF](https://arxiv.org/pdf/2611.35914v1) · [HTML](https://arxiv.org/html/2611.35914v1)
- **通读：** 已完成
- **核查范围：** 正文及附录 A–D；重点核对场景记忆与坐标、评测条件、源码和公开数据口径。未运行训练或硬件实验。
- **归档：** [项目页](../sites/lingbot-navi.md) · [固定版源码](../repos/lingbot-navi.md)
- **知识映射：** [论文节点](../../wiki/entities/paper-lingbot-navi.md)

## 内容提要

- §3：局部重建赋予语义 patch 三维位置；训练好的空间编码器可读独立局部坐标块，坐标路径以参考块表示，局部规划单独负责运动。
- §4 与附录 B：区分模拟器负责路径的目标预测和学习控制负责路径跟踪的动作生成；同一 Map 2.0 动作生成设置下，请求成功率远高于整段成功率。
- §5 与附录 A、C、D：训练场景、诊断用场景与正式测试不等价；记忆更新、歧义澄清与有效查询长记忆仍有改进空间。
