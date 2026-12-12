# FLUX 3 Action：一手资料复核

- **原文：** <https://github.com/black-forest-labs/flux-action/blob/aea7863fbbbda1e282fa7bde2054e290bf09b3f8/README.md>
- **核对范围：** 固定 README 和模型入口、训练/推理文件与示例边界。
- **通读：** 已完成

BFL 仓把训练与 BF16/FP8r 推理实现放到独立文件；模型以图像、机器人状态和文本为条件，联合去噪后续画面与动作。

未来画面连贯并不验证控制闭环可靠；LeRobot 接入及 standalone 仓的输入动作契约需分别核对。
