# facebookresearch/ijepa — 官方 I-JEPA

- **类型：** 官方源码
- **代码：** <https://github.com/facebookresearch/ijepa>
- **核对版本：** `52c1ae95d05f743e000e8f10a1f3a79b10cff048`
- **许可证：** CC BY-NC 4.0（仓库 LICENSE）
- **核验日期：** 2026-12-25
- **通读：** 已完成
- **核对范围：** README 全文、LICENSE、main.py、src/train.py、src/helper.py、src/masks/multiblock.py、configs/in1k_vith14_ep300.yaml；静态 Python 语法核查，未下载大权重或训练。

README 提供 IN1K H/14、H/16 与 IN22K H/14、G/16 checkpoints、logs、训练配置。入口 `python main.py --fname configs/in1k_vith14_ep300.yaml --devices cuda:0` 为本地示例，不代表可在用户8GB 3070重现16卡大模型实验；SLURM 入口 `main_distributed.py`。

具体训练 `src/train.py` 的 `forward_target` 在 no_grad 中编码完整图像并归一化，`apply_masks` 选目标 patch；`forward_context` 调 encoder/predictor；smooth-L1 后反向传播并将在线 encoder EMA 到 target。未执行训练或验证权重体积。

## 对 wiki 的映射

- [项目详情](../../wiki/entities/paper-sa-2301-08243-i-jepa-self-supervised-learning-from-images-with.md)
