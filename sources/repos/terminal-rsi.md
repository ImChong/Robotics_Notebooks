# Terminal-RSI 官方代码、训练配方与权重状态

- **类型：** 官方代码库
- **论文：** [arXiv v3](https://arxiv.org/abs/2610.22192v3)，见[论文归档](../papers/terminal-rsi-arxiv-2610-22192.md)。
- **项目页：** [作者项目主页](https://jyyang26.github.io/terminal-rsi/)
- **代码：** [Terminal-RSI 源码固定提交](https://github.com/jyyang26/Terminal-RSI/tree/8f1e700fa1a68b1deb5cf350c2dafc7dc6fe00e8)，Apache-2.0，第三方保留各自许可。
- **权重：** [Terminal-RSI-27B](https://huggingface.co/Teriminal-RSI/Terminal-RSI-27B/tree/dcee3ff8a4e59c8c852852f0cbdbe708e5ecd276)，模型卡 Apache-2.0，文件列表包含 11 个 safetensors 分片，未下载权重。
- **核对范围：** 根 README、配方说明、RPR-2 启动入口与公共参数、异步调度、训练样本奖励后处理和模型卡文件清单。
- **通读：** 已完成

## 发布边界

作者公开了 RPR 两阶段配方、Harbor 集成、奖励实现和评估入口。配方需要自行准备任务目录与初始化资产；公开最终权重不是两阶段的 actor/critic 初始化包。README 明确说 RSR 数据流水线不在本次发布内；未核实论文完整数据、所有阶段检查点或完整复现所需的评测日志均可下载。

## 实际运行入口

RPR-2 由 `examples/terminal_rsi/run_rpr2_spr.sh` 选择 SPR，通过 `common.sh` 启动 `train_async.py`。RolloutManager 调用 Harbor 插件封装隔离任务采样；在转为训练批次时调用 SPR 后处理，异步训练驱动重叠调度下一批与当前批的优化。根据阶段冻结窗口，分开更新价值模型和策略。

仅静态核对入口与调用链；不启动沙箱、远程执行、训练或权重推理。
