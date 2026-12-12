# MaskPrompt: Open-Vocabulary Affordance Segmentation with Object Shape Mask Prompts / 用掩膜提示做开放词汇可供性分割

> 一手资料核对，保留链接与结论，不转存出版社正文。

- **原始链接：** <https://ojs.aaai.org/index.php/AAAI/article/download/32200/34355>（PDF SHA-256：`a694514eb40630ee945df8caa35e27a200172c7fb9f0e3f291a1b1b57fc0e0e5`）
- **通读：** 已完成
- **核对范围：** AAAI 2025 论文正文、图 1–5、表 1–4 与参考文献。
- **核对日期：** 2026-12-12。
- **沉淀：** [独立论文节点](../../wiki/entities/paper-aff-maskprompt-open-vocabulary-affordance-segmentation-with.md)。

## 方法、评测与边界

- 开放词汇检测提供物体候选，分割模型据提示产出掩膜；掩膜提示特征增强把实例与整图信息结合。类别无关的掩膜解码器预测细部区域，再同 CLIP 文本分类嵌入进行相似度匹配，并测试细粒度描述提示。
- 表 1 的 OVAS-25 含 28 个实体类和 25 个可供性类。ResNet-101 配置 mIoU 71.26，OV-PARTS 为 65.99；IIT-AFF 和 UMD 另列为闭词汇场景，不把三组结果混评。
- 二维分割无几何可达性、抓稳或碰撞避让保证，物体掩膜先验的错误会继续传给分割。

## 可复现边界

本次未核实该论文有可审计的官方训练或部署源码。
