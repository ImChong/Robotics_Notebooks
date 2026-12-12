# Object-Based Affordances Detection with Convolutional Neural Networks and Dense Conditional Random Fields / 目标检测、卷积和稠密 CRF 联合的物体可供性识别

> 一手资料核对，保留链接与结论，不转存出版社正文。

- **原始链接：** <https://www.csc.liv.ac.uk/~anguyen/assets/pdfs/2017_IROS_CRFSeg.pdf>（PDF SHA-256：`141e4c06f670aa5db7949c374339ec647db0f61aaf2594d3e7e7269f748e032f`）
- **通读：** 已完成
- **核对范围：** IROS 2017 全文（利物浦大学作者存档）、图 1–7 与表 I–IV。
- **核对日期：** 2026-12-12。
- **沉淀：** [独立论文节点](../../wiki/entities/paper-aff-object-based-affordances-detection-with-convolutional-ne.md)。

## 方法、评测与边界

- 检测器从 RGB 找候选框，深度 CNN 在框内预测部位类别；稠密 CRF 利用局部对比修正边界。由掩膜中心和二维点的协方差主方向拟合椭圆，再结合深度和坐标关系估计六自由度抓取系。
- 表 III 的加权 F 值：框内 CNN 为 68.57，加稠密 CRF 后为 69.62。另在 WALK-MAN 上，表 IV 六类物体平均成功率 90.0% 对矩形基线 76.7%；抬起并保持 10 秒计为成功。
- 把候选区域都当作可抓是机器人实验假设，不能推出模型验证了倒水、切割或长程任务。

## 可复现边界

论文指向作者项目页，但本次未确认可审计训练代码或真机控制实现。 源码或项目入口：<https://sites.google.com/site/ocnncrf/home>。
