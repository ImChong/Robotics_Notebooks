# LibreYOLO26 官方发布文章与使用手册

- **作者：** Xuban Ceccon（LibreYOLO 独立项目维护者）
- **项目：** <https://www.libreyolo.com/research/libreyolo26>
- **使用文档：** <https://www.libreyolo.com/docs/models/libreyolo26>（v1.10.0）
- **软件 DOI：** <https://doi.org/10.5281/zenodo.25725781>，Zenodo Software 记录 2026-12-28，GitHub CITATION.cff 与 DataCite API 交叉核对；不是论文 DOI。
- **代码：** <https://github.com/LibreYOLO/libreyolo26>；[固定版本](https://github.com/LibreYOLO/libreyolo26/tree/47873d71d1b95d3c06532a5bb1ac725984bb1e7c)
- **模型：** <https://huggingface.co/LibreYOLO>
- **核对范围：** 2027-01-01，官方发布页及完整模型文档 HTTP 200、主文、架构、五任务指标及图表文字、训练、验证、导出、许可说明和软件引用。未观看视频，Tech report/arXiv 明确 coming soon，当前作为已发布软件项目归档，不虚构论文。
- **通读：** 已完成

## 摘要与归纳

- 2026年12月发布；CNN HGNetv2 + CSP-PAFPN 颈部及部分 self-attention；解耦 anchor-free head 直接预测框，常规 NMS。分类无 neck；五种规模 n/s/m/l/xl 与五种任务构成 25 个成品，另有五个 Objects365 检测预训练版本。不是 Ultralytics YOLO26 实现，不是 NMS-free。
- 最小目标检测 41.78 COCO box AP50:95、3.38M、1.798 ms；最大目标检测 57.71 AP、55.18M、13.997 ms。同一硬件 T4 TRT FP16 batch1、仅模型及解码，不含图像加载和 NMS，参见[基准源码](../repos/libreyolo26.md)。
- 使用独立 MIT 主库 LibreYOLO ≥1.10.0 的调用接口；LibreYOLO26 模型代码另 Apache-2.0，其他模块各自许可。官方文档介绍 predict、train、val、export；ONNX 等输出不含 NMS，部署需预处理与解码过滤。Pose benchmark 只解码20人候选，默认导出300；INT8 未测试。
- RF100-VL：100 个各自训练/验证/测试集的检测数据集，作者称 n/s/m/l/xl 57.7/59.7/60.2/60.9/61.3 mAP，对照引用 Roboflow YOLO26/YOLO11 自己的训练设定，不是训练时长和配方完全受控。
- LICENSE 标签不覆盖全部数据权利。见[权重及上游许可](../models/libreyolo26-hf.md)。作者宣传 commercial use/SOTA 不等同独立复现或全面商用清权。
