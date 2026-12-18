# robbyant-research/VR4WAM

- **类型：** repo
- **维护者：** 香港科技大学、南京大学、诺丁汉大学、蚂蚁集团 Robbyant
- **官方仓：** https://github.com/robbyant-research/VR4WAM
- **版本：** [`625d85a201b8a603d51af03665b9c87a7da26ad0`](https://github.com/robbyant-research/VR4WAM/tree/625d85a201b8a603d51af03665b9c87a7da26ad0)
- **源码入口：** https://github.com/robbyant-research/VR4WAM/blob/625d85a201b8a603d51af03665b9c87a7da26ad0/scripts/train.py
- **论文：** https://arxiv.org/abs/2612.12528v2
- **项目页：** https://robbyant-research.github.io/VR4WAM/
- **映射：** [论文详情](../../wiki/entities/paper-vr4wam.md) · [论文归档](../papers/vr4wam.md)

官方代码和模型公开，约 24,000 小时预训练原始数据不公开。复现时需匹配训练与评测的空间组合、动作归一化统计、数据版和检查点。

核对的是公开源码及文档，未在本次运行完整训练或评测。

- **异步部署源码：** [RTC 调度器](https://github.com/robbyant-research/VR4WAM/blob/625d85a201b8a603d51af03665b9c87a7da26ad0/scripts/deploy/rtc_policy_runner.py) · [重锚与引导推理](https://github.com/robbyant-research/VR4WAM/blob/625d85a201b8a603d51af03665b9c87a7da26ad0/src/vr4wam/research/rtc_inference.py) · [固定权重清单](../models/vr4wam.md)。
