# DemoFoundry 源码与 H3 渲染权重 / Source and H3 Renderer Adapter

- **代码：** [RobbinW/DemoFoundry 固定版](https://github.com/RobbinW/DemoFoundry/tree/6c40eeb957347fcf38b0733f95fae8136b2d3772)，仓库根许可证 MIT，第三方模型相关内容单独看版权文件。
- **权重：** [DemoFoundry H3 固定版](https://huggingface.co/RobbinWang123/demofoundry-h3/tree/b2d7893cefa36823ec5126686f89f5dfcab4373d)，公开文件 `DemoFoundry-H3.safetensors` 为 rank-32 LoRA，不是基础 H3 或下游机器人策略；适用 MiniMax-H3 社区许可。模型所需基础权重和运行依赖另取。
- **核对范围：** README、发布树、Marvin 样例的 `run.py`、`simulate.py`、`export_episode.py`、`render_wrist.sh` 与 H3 推理说明、模型卡和数据卡；仅对仓库已载的预览运行 ffprobe，未重新生成。
- **通读：** 已完成

- `examples/marvin/run.py` 校验 Blender、FFmpeg 及目录，调用 `simulate` 用实拍头部相机首帧重建、执行双臂程序、验证堆叠并检查轨迹；通过后启动 `src.export_episode`，写三路代理视频与 50 Hz 状态和动作目标，按 `frame_state_index` 对齐 25 fps 视频。
- `render_wrist.sh` 将左腕代理视频裁到前六秒并启动 `inference.h3.render`，提供实拍参考、H3 基础模型及 LoRA。现场仅核对仓库预览：代理展示 MP4 25 fps、约 37.88 秒；并排对照 24 fps、6 秒。它们是发布预览，不能用于验证策略闭环。
- 已发布可执行部分为 Marvin 数据生成示例和 H3 渲染推理；不从仓库推断全量配对构建、渲染器训练、LTX 权重或下游真机策略已发布。

- [项目页归档](../sites/demofoundry-project.md) · [资产数据](../datasets/demofoundry-real-proxy.md)
