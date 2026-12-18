# Joint Instance Segmentation and Grasp Detection 一手资料归档

- **原文：** [作者或项目维护方资料](https://arxiv.org/abs/2107.05287v2)
- **核对范围：** 通读 ICRA 2021 RGB-only 原文 2107.05287v2 §§I–VII（7 页）与 BMVC 2021 深度扩展 2111.11114v1 §§1–7（18 页，含损失、HHA 消融、失败样例及真机说明）。
- **通读：** 已完成

掩码回答抓谁，抓取头回答夹在哪里；共享特征可降低重复计算。Ainetter 与 Fraundorfer 的深度感知联合工作是同类一手对照，截图里的缩写不能唯一确认就是该论文。

对 wiki 的映射：[联合实例分割与平面抓取检测](../../wiki/methods/joint-grasp-detection-segmentation.md)。

- **扩展工作：** [BMVC 作者版正文及补充](https://arxiv.org/pdf/2111.11114v1) · [ICRA 作者代码](https://github.com/stefan-ainetter/grasp_det_seg_cnn)。

## 全文复核

ICRA 作者代码名 grasp_det_seg_cnn，预测语义掩码、每类取最优候选，不能区分同类实例。BMVC 后续加入由抓取中心提示的实例掩码和相对深度分支；OCID_grasp 同一划分里的 95.95%→97.09% 是图像抓取准确率，非真机。截图缩写近似，但未注论文全称，不能断言为老师指定版本。
