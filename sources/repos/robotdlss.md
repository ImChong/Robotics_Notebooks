# allenai/RobotDLSS 推理实现

- **仓库：** [官方固定提交 d0236dc](https://github.com/allenai/RobotDLSS/tree/d0236dcd911db043ea2770373d5398d220abeaff)，pyproject 0.3.0。
- **项目：** [RobotDLSS](https://allenai.github.io/RobotDLSS/) · [论文](https://arxiv.org/abs/2612.14021v2) · [模型](https://huggingface.co/allenai/RobotDLSS) · [数据](https://huggingface.co/datasets/allenai/RobotDLSS-MolmoSpaces)。
- **许可：** 根 LICENSE 明示 pending、仅邀请协作者研究和评估、不得再分发；不能称正式开源。NOTICE 区分 DINOv3 与 FLUX.2-klein 上游条款。
- **核对范围：** README、LICENSE、NOTICE、pyproject、docs/quickstart.md、inputs.md、references.md、distilled.md、data.md、API/CLI 入口与 loader、fast_render、stream/stream_memory、distilled/runtime、rerender 主要模块，72个 Python 源/测试文件 AST 解析；源码部分训练/参考路径是占位。未加载权重、未执行上游模型或测试（当前环境无 torch，代码许可范围也需确认）。
- **通读：** 已完成

## 运行入口与差异

- `robotdlss render` 对应 `robotdlss.cli:main`，先 _check，再 from_pretrained、render_clip；clip.load_clip 加载相机和 refs.json，api.render 统一时间、姿态、短边/patch尺寸、optional padding，inputs.build_batch，然后 loader.render → FastRenderer.render → stream_memory.stream，写出视频/帧及 render_info.json。
- full 的 `speed=reference` 路径 loader.make_fast 返回 None，loader.render 调用 stream.stream；该函数在公开版本是 NotImplementedError 占位，不能据文档断言所有模式可运行。CLI 默认 fast，官方推荐首次 balanced。
- distilled.from_pretrained 加载所选变体而非 FLUX.2 基模；open_stream → api.Stream.step → 首帧 DistilledStream.reset 后每帧 DistilledStream.step。流一次只能处理一相机、GPU tensor 可零CPU往返；多机位需要单独模型或串行 render。
- rerender/worker.py 负责仿真状态 replay、step0 参考与 styles/refgen、render.render_episode、数据输出和 split；不是 RobotDLSS 训练源码。
- full 官方 quickstart 17 GiB 空闲显存、24GB 推荐，首次下载约13GB。蒸馏 L/M/S 作者报告约3/2.5/2 GiB 显存（L40S/H100协议）；消费卡和端到端控制时延需实测。

[项目归档](../sites/robotdlss.md) · [知识页](../../wiki/entities/paper-robotdlss.md)
