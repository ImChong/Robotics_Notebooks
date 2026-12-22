# 360°-JEPA 学生编码器权重

- **模型仓：** <https://huggingface.co/Sofilyzia/360-JEPA>
- **版本：** [755a68d38dca0afc7a520aa72f251acdae96471c](https://huggingface.co/Sofilyzia/360-JEPA/tree/755a68d38dca0afc7a520aa72f251acdae96471c)
- **核对日期：** 2026-12-22
- **相关资料：** [论文](../papers/360-jepa.md) · [源码](../repos/360-jepa.md)

公开仓提供三个约 1.21 GB 的 ViT-L/16 学生编码器。三个文件均以匿名范围请求验证可取得字节（HTTP 206），未下载全量权重。

| 文件 | 初始化 |
|---|---|
| `360-jepa-p-dinov3-l.pth` | DINOv3-L，概率目标 |
| `360-jepa-c-dinov3-l.pth` | DINOv3-L，连续目标 |
| `360-jepa-c-mtpano-140k.pth` | MTPano-140k，连续目标 |

[权重卡](https://huggingface.co/Sofilyzia/360-JEPA/blob/755a68d38dca0afc7a520aa72f251acdae96471c/README.md)明确三个检查点均受 DINOv3 License 约束。MTPano 变体还使用以 Apache 2.0 发布的 MTPano-140k 上游权重。发布文件只包含学生编码器，论文报告的 V-JEPA 2.1、MTPano-408k 续训及 DINOv3 6.7B 等权重未列于此发布。
