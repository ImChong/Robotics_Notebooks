# JOP-Lee/READ：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/JOP-Lee/READ
- **入库日期：** 2026-12-10
- **核对范围：** `README.md`、`LICENSE`、`MyRender/setup.py`、`src/MyRender/setup.py`、`train.py`、`viewer.py`、`READ/pipelines/pipeline.py`、`READ/pipelines/ogl.py`、`READ/models/unet.py`、`READ/utils/train.py` 与 `configs/train_example.yaml`。
- **通读：** 已完成
- **核对的提交：** `77bbfa369124b988e98745ca735cd43b990fb1f9`
- **README：** https://github.com/JOP-Lee/READ/blob/77bbfa369124b988e98745ca735cd43b990fb1f9/README.md
- **维护方短描述：** AAAI2023，implementation of "READ: Large-Scale Neural Scene Rendering for Autonomous Driving", the experimental results are significantly bet…
- **文档段落：** 入门指引、训练说明、引用信息
- **核对结论：** 该仓库为 AAAI 2023 论文 *READ: Large-Scale Neural Scene Rendering for Autonomous Driving* 的官方 PyTorch + CUDA + OpenGL 实现，用于大尺度自动驾驶街景的神经点云渲染、新视角合成以及场景拼接/编辑。核心架构由 `MyRender` CUDA 扩展（编译点云投影模块 `pcpr`，含带屏幕与 `src/` 无头版本）、`READ/pipelines/ogl.py` 中的 `TexturePipeline`（联合优化 `PointTexture`/`MeshTexture` 可学习神经描述符与 `READ/models/unet.py` 多尺度门控卷积 `UNet`）以及 `VGGLoss` 组成；训练入口 `train.py` 通过 `run_epoch` 交替执行 Adam（网络）与 RMSprop（神经纹理）优化并保存检查点，实时查看器 `viewer.py` 基于 `glumpy`、`OffscreenRender` 与 `OGL` 将神经渲染结果共享至 OpenGL 屏幕纹理。仓库 `LICENSE` 为 GPL-2.0 且 `README.md` 额外声明禁止商用（`Commercial use is forbidden`），示例场景数据与预训练权重托管于 Zenodo 外部链接。
- [MyRender/setup.py](https://github.com/JOP-Lee/READ/blob/77bbfa369124b988e98745ca735cd43b990fb1f9/MyRender/setup.py)
- [READ/pipelines/ogl.py](https://github.com/JOP-Lee/READ/blob/77bbfa369124b988e98745ca735cd43b990fb1f9/READ/pipelines/ogl.py)
- [train.py](https://github.com/JOP-Lee/READ/blob/77bbfa369124b988e98745ca735cd43b990fb1f9/train.py)
- [viewer.py](https://github.com/JOP-Lee/READ/blob/77bbfa369124b988e98745ca735cd43b990fb1f9/viewer.py)
