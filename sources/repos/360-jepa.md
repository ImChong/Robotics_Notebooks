# DeepCybo-PhysAI/360-JEPA 官方源码

- **链接：** <https://github.com/DeepCybo-PhysAI/360-JEPA>
- **核对版本：** [af95f98c8347b56466fa90742b88426cc5fbc611](https://github.com/DeepCybo-PhysAI/360-JEPA/tree/af95f98c8347b56466fa90742b88426cc5fbc611)，2026-12-22 核对
- **代码与文档许可：** MIT。随仓的 EquiSSL 评测子集有单独的 MIT 许可。上游 V-JEPA、DINOv3、SphereUFormer、Detectron2 和各数据集各有条款。
- **项目页：** [官网](https://deepcybo-physai.github.io/360-JEPA/) · [归档](../sites/360-jepa.md)
- **论文：** [arXiv v2](https://arxiv.org/abs/2612.22573v2) · [归档](../papers/360-jepa.md)
- **相关发布：** [权重](../models/360-jepa.md) · [恢复数据](../datasets/panoenhance-10k.md)

## 发布入口

| 入口 | 核对所得 |
|---|---|
| `datasets/prepare_85k.py` | 按 `datasets/85k.tsv` 校验本地文件路径和摘要，写出训练清单 |
| `torchrun … train.py --config configs/dino_c.yaml …` | 单节点 CUDA，支持 1、2、4、8 卡。DINOv3-C、DINOv3-P、V-JEPA-C 的 ViT-L/16 配置已发布，论文的 DINOv3-P 同步批次设置用 4 卡。官方配置的旋转角固定采样于 0–90°，可切换同坐标系对照 |
| `extract.py --config … --checkpoint …` | 调用 `pano_jepa.models.encoder` 与 `pano_jepa.data.read_erp/normalize`，保存 16×32×1024 的 patch 特征。用现成权重时无需单独下载骨干 |
| `datasets/prepare_eval.py`、`evaluate.py` | 冻结评测依赖本地数据，周期实例头另需 Detectron2、ViTDet 初始权重和编译 NMS。默认 all 为 13 项，补齐两处本地 OmniEgoPose 路径才运行姿态项 |

静态阅读了 README、训练配置、`train.py`、`extract.py`、`evaluate.py`、`pano_jepa/{data,geometry,models}.py` 及数据、评测指南。概率分支的发布代码先在教师格点计算原型 logits，再周期插值 logits 并中心化、温度缩放和归一化。连续分支在插值前后分别做通道归一化。没有执行训练或完整评测。

## 数据获取边界

训练发布的是 85,000 条带校验和的清单和整理脚本，需自行取得原始 RGB 文件。

| 来源 | 清单条数 | 获取与条款 |
|---|---:|---|
| [Holo360D](https://huggingface.co/datasets/ouou123/Holo360D) | 35,437 | 数据仓公开且未设门禁，[数据卡正文](https://huggingface.co/datasets/ouou123/Holo360D/blob/main/README.md#license)标 CC BY-NC 4.0 |
| [PanoDecouple 的 SUN360](https://huggingface.co/datasets/zhengli1013/Pano_data) | 24,632 | Hub 卡片标 Apache-2.0，原图权利仍按源素材确认 |
| [Structured3D](https://structured3d-dataset.org/) | 18,000 | 数据按 Structured3D Terms of Use，需提交协议表申请下载 |
| [Bath 发布的 Matterport3D 全景扩展](https://researchdata.bath.ac.uk/1126/) | 6,931 | 数据档案把压缩包标为 CC BY 4.0，按仓库要求使用原始全景 RGB |

Stanford2D3D 需从[上游](https://github.com/alexsax/2D-3D-Semantics)接受数据许可协议后取得。官方源码提供 OmniEgoPose V5 indoor 姿态轨道的实现和所需文件结构，发布说明未提供该版本所需的两套数据目录。
