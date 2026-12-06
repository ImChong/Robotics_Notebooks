# BofangJia/SIP 源码归档

- **类型：** repo
- **代码：** <https://github.com/BofangJia/SIP>
- **许可证：** MIT
- **论文：** [arXiv v1 归档](../papers/sip-arxiv-2612-06153.md)
- **项目页：** [官方项目页归档](../sites/sip-self-imagination-post-training.md)
- **核查日期：** 2026-12-06

README 区分 LIBERO、LIBERO-Plus 和 RoboTwin 2.0 所需底模、模拟器、权重及环境。静态核对了 `sip/__main__.py`、`sip/method/loop.py`、`sip/method/data.py`、`sip/method/train.py`；入口 `python -m sip loop` 依次调用 rollout、pack 和分布式训练。未运行训练、模拟器或真机，也未确认可下载的最终 SIP 权重。

对应 [SIP](../../wiki/entities/paper-sip-self-imagination-post-training.md)。
