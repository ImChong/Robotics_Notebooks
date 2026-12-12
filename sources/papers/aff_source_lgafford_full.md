# LGAfford-Net: A Local Geometry Aware Affordance Detection Network for 3D Point Clouds / 面向点云的局部几何可供性检测

> 一手资料核对，保留链接与结论，不转存出版社正文。

- **原始链接：** <https://openaccess.thecvf.com/content/CVPR2024W/DLGC/papers/Tabib_LGAfford-Net_A_Local_Geometry_Aware_Affordance_Detection_Network_for_3D_CVPRW_2024_paper.pdf>（PDF SHA-256：`22dbd904a1d2704008b76652aa7c79e20fcf9145480287330f3fa08ee91a46cd`）
- **通读：** 已完成
- **核对范围：** CVPR Workshops 2024 论文正文、图 1–6、表 1–2 与参考文献。
- **核对日期：** 2026-12-12。
- **沉淀：** [独立论文节点](../../wiki/entities/paper-aff-lgafford-net-a-local-geometry-aware-affordance-detection.md)。

## 方法、评测与边界

- 作者的 SGC 将局部几何描述与邻域图上的 EdgeConv 特征结合，再用按可供性类别分开的预测头输出逐点结果。联合二元交叉熵和 Dice 项，针对少数前景点容易被背景吞没的问题；不把互相重叠的类别强制归一为一次单选。
- 表 2 在 3DAffordanceNet 数据上报告平均 mIoU 为 21.7，对照为 17.8；平均 mAP 为 47.8 对 46.4。Grasp 类 mIoU 为 18.3 对 13.9，但该类的 AP 为 38.8 对 43.9，指标并不一致。
- 表中是离线点云预测；稀疏、低重叠或有遮挡的真机输入仍需评估。

## 可复现边界

本次未核实该论文有可审计的官方训练或部署源码。
