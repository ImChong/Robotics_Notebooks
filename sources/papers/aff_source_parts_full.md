# Towards Affordance Detection for Robot Manipulation Using Affordance for Parts and Parts for Affordance / 用可供性分部件，再用部件认可供性

> 一手资料核对，保留链接与结论，不转存出版社正文。

- **原始链接：** <https://iis.uibk.ac.at/public/papers/Rezapour-2019-AR.pdf>（机构存档的可阅读 PDF）
- **通读：** 已完成
- **核对范围：** 因斯布鲁克大学机构库公开的同行评议后作者稿，第 1–6 节、图表与参考文献。
- **核对日期：** 2026-12-12。
- **沉淀：** [独立论文节点](../../wiki/entities/paper-aff-towards-affordance-detection-for-robot-manipulation-usin.md)。

## 方法、评测与边界

- 对 RGB-D 投影点云只使用深度几何，先分局部平面片。标注中共享一组可供性的相连片构成训练部件，词典记录片型和部件类型；推断时用 MRF 结合片型频率与邻片曲率预测部件，再用部件级形状描述训练可供性分类器。
- 表 2 的新实例两折测试平均排序加权 F 值为 0.28，所列 ResNet 为 0.14。表 10 的真机多物体场景抓取平均 90%，是给定类别后抓住并抬起的代理验证，不是工具用途完成率。
- 单视角的薄片和遮挡区易误分，相邻部件约束和多视角是讨论中的改进方向；舀取或盛液本身没有通过抓起动作验证。

## 可复现边界

本次未核实该论文有可审计的官方训练或部署源码。
