# DexLink 公开实现与资源 / Public Implementation and Resources

- **代码：** [meenalparakh/dexlink 固定版](https://github.com/meenalparakh/dexlink/tree/2b54b109b69e75608797daf81828fdbaabf28582)；自有代码与资产 MIT，第三方素材仍依原条款。
- **发布物：** [作者资源说明](https://github.com/meenalparakh/dexlink/blob/2b54b109b69e75608797daf81828fdbaabf28582/docs/resources.md)列出检查点、运行时资产的下载与 SHA-256 校验，检查点共 42 套。原始 MANO、OakInk、ARCTIC 不随包分发。
- **核对范围：** 固定版 README、安装和资源文档、`pyproject.toml`、参考构建入口及 CLI 工作流；本地核对实际目录，不下载完整权重和资产。
- **通读：** 已完成

- 从任务 YAML 启动 `dexlink-reference` 可运行独立重定向作业，再调用 `build_sequence_from_spec` 导出 RL 可读序列；可选 Drake 去穿透处理。训练入口 `dexlink-train` 使用参考文件；评估必须选正步数检查点，默认取策略均值。
- 在固定版运行 `python -m dexlink list` 实际列出 40 个任务与 3 个教程，其中 lift_mug 标为需先训练，其余提供已训练步数。没有安装外部资产时，`python -m dexlink check lift_mug` 报教程 URDF 缺失，不能把目录可列出当作模拟器已运行。
- 作者指定 Genesis fork 提交 `65883d3e9ad1c6704dc5217be742ba63e0275a73`，运行与重定向依赖分装。新构造参考需要外部源数据，预制任务评估使用单独分发的运行资产和权重。
