# ViSPLA: Visual Iterative Self-Prompting for Language-Guided 3D Affordance Learning / 视觉迭代自提示的语言引导三维可供性学习

> 一手资料核对，保留链接与结论，不转存出版社正文。

- **原始链接：** <https://papers.nips.cc/paper_files/paper/2025/file/5eee634cb9729b8bcc2ec9f2a46a74ae-Paper-Conference.pdf>（PDF SHA-256：`56bb449a0fe82160b148a552959eef7a2b909d1912a6895e84d3e400e1672ffd`）
- **通读：** 已完成
- **核对范围：** NeurIPS 2025 论文正文、实验、补充章节与论文清单。
- **核对日期：** 2026-12-12。
- **沉淀：** [独立论文节点](../../wiki/entities/paper-aff-vispla-visual-iterative-self-prompting-for-language-guid.md)。

## 方法、评测与边界

- 先用语言条件和点云得到初始掩膜；IDGSP 从当前掩膜提取几何线索并生成新的视觉提示，多阶段解码器据此融合点特征更新掩膜。INAFS 使用隐式三维场监督，SCSP 约束不同阶段的多尺度频域一致性并限制不必要的空间抖动。
- 表 1 的 LASO Unseen 平均 IoU 为 17.1、AUC 81.5，GEAL 对应 16.7、80.9。PIAD 和 LASO 是独立分割基准；另将 LASO 到 PIAD 跨数据集迁移与域内评估分列。
- 不是抓取姿态或控制器；论文开源清单未提供可复现代码入口，未运行模型。

## 可复现边界

论文开源清单未提供可复现代码入口，展示页不是源码发布。 源码或项目入口：<https://hritam-98.github.io/VisPLA/>。
