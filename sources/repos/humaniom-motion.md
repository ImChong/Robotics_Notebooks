# LogosIntelligenceLab/Humaniom-Motion

- **URL：** <https://github.com/LogosIntelligenceLab/Humaniom-Motion>（b386ff74c8604c0eb390aad6c3194db7fa66f92a）
- **模型与实际源码：** <https://huggingface.co/DS-Zeng/Humaniom-motion>（fe02433bbe504e9bb9d151c19654893a7ecd8d06，17文件，总11,110,383,149 bytes）
- **核对范围：** README 全文、模型卡全文，固定 HF 代码配置11个文本文件下载；阅读 `modeling_humaniom.py:Model.infer/reconstruct`、`processing_humaniom.py` 的 Video/Track/保存字段，postprocessing 的 join 和 clean/filter 函数入口与语义；未运行 11.1GB 模型或视频。
- **通读：** 已完成

GitHub 只有 README 与素材，官方推理 Python 随 HF model bundle 发布，不可误判未开源码。HF card 未列 license，GitHub 文件无 LICENSE，不据此宣称 Apache/MIT。该模块估计单目第一视角 RGB 视频 22 身体点及每手21点、相机轨迹和内参；每轨保留帧必须依据 frame_index 对齐而非数组行号。30Hz采样，61帧窗 stride52，9帧重叠；剪切/大间隙重置镜头坐标。使用后续帧过滤，非在线因果重定向。流程 Model.infer→Video.windows→predict→join→clean→select/merge→Motion.save/visualize。相机系 x右 y下 z前，world 为镜头段局部无外部重力锚定。

README 旧版本九工厂录像48,575输入帧，H100 BF16 batch4 compile 373.5fps，峰值14.53GiB，含 decode/filter 但不含模型加载、编译、保存/渲染；官方技术博客 >500fps 是另一个标注流水线表述，未给同配置，不能混用。270帧 offload 测试 H100 pinned198.7fps/3.75GiB，4090(48GB) pinned97fps/3.71GiB，限制 allocator5GiB，不是真正低显存卡实测。

[博客](../sites/openhumaniom.md) · [对应实体](../../wiki/entities/openhumaniom.md)。
