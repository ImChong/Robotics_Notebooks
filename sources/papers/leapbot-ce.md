# LeapBot-CE: Learning Cloud-Edge Interfaces for Asynchronous World Action Models

- **类型：** paper
- **机构：** 香港科技大学（广州）、零跑汽车、香港科技大学、东南大学
- **原文：** [arXiv 2612.13438v1](https://arxiv.org/abs/2612.13438v1) · [HTML](https://arxiv.org/html/2612.13438v1) · [PDF](https://arxiv.org/pdf/2612.13438v1)
- **代码：** https://github.com/LeapWM/leapbot-ce
- **核对范围：** 2612.13438v1，16 页；方法、实验、局限与随文附录，重点见下列对应页。
- **通读：** 已完成

## 核心摘录

1. §3 将 K/V 上下文压成规划 token；边缘 1.02B 动作专家用当前观测接地，对同一当前动作目标用新鲜和延迟上下文训练，既看缓存年龄也保留机器人独立上下文。 对 wiki 的映射：[详情](../../wiki/entities/paper-leapbot-ce.md#核心原理)。
2. §4 与附录：40 个环境步延迟下 LIBERO 70.7%，无成对陈旧上下文监督为 4.4%；70.7% 是绝对成功率不是相对保留率。论文另有指定设备与受控网络实测，不能把仿真延迟扫描视作现场 Wi-Fi SLA。分别监测有效上下文年龄、重规划时间和最差延迟。 对 wiki 的映射：[详情](../../wiki/entities/paper-leapbot-ce.md#评测)。
3. 作者已公开可追溯入口。本次仅静态核对源码，未训练、跑仿真或部署真机。 对 wiki 的映射：[详情](../../wiki/entities/paper-leapbot-ce.md#工程实践)。
