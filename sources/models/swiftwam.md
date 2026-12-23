# SwiftWAM 官方检查点

- **模型库：** [Laplx/SwiftWAM](https://huggingface.co/Laplx/SwiftWAM)
- **核对日期与版本：** 2026-12-23，[模型卡与文件树 f8e0014](https://huggingface.co/Laplx/SwiftWAM/tree/f8e00149148dd8dcbd3797468bb8616c9692b9e9)。
- **配套资源：** [论文归档](../papers/paper-swiftwam.md) · [项目页归档](../sites/swiftwam.md) · [代码归档](../repos/swiftwam.md)

| 路径 | 已公开文件 | 发布配置 |
| --- | --- | --- |
| `robotwin/` | `wm.pt`，三个种子的 `idm_s0.pt`、`idm_s1.pt`、`idm_s2.pt` | RoboTwin 2.0 3D 重渲染、DINOv2-S，世界模型内置当前帧规范化槽 |
| `libero/` | `wm.pt`、`canon.pt`，三个种子的 `idm_s0.pt`、`idm_s1.pt`、`idm_s2.pt` | LIBERO 合成数据、DINOv3-S，独立单帧规范化器 |

模型卡标注 MIT，并声明 LIBERO 检查点同时受 DINOv3 许可约束。LIBERO 所需的 DINOv3-S 编码器需另行申请访问，Flan-T5-Large 亦按模型 ID 单独加载。同步与异步共享同一组权重；本次核对的文件树没有 LIBERO 无改写增强检查点、SwiftWAM-Hist 或真机检查点。已核对模型卡和文件清单，未下载整套权重或运行推理。
