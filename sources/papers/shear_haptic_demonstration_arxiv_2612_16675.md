# SHEAR: Shaping Contact-Rich Assembly Policies with 1-DOF Compressive Force Feedback at Demonstration Time

- **原文：** [arXiv v1](https://arxiv.org/abs/2612.16675v1) · [PDF](https://arxiv.org/pdf/2612.16675v1) · [HTML](https://arxiv.org/html/2612.16675v1) · [作者资料](https://jdi-5701.github.io/SHEAR/) · [固定源码快照](https://github.com/JDi-5701/SHEAR/tree/f5fe59b69605c57692dfb233062a371b36bd1e4b)
- **通读：** 已完成
- **范围：** arXiv v1 正文与相关实验附录，重点核对§V-C 与表 I、卡滞接触比例。
- **作者/维护方：** Junsheng Ding、Yaoshi Luo、Yanbing Liu、Weihang Li、Benjamin Busam、Michael Beetz（不来梅大学、慕尼黑工业大学、MCML）。

## 核对记录

- 方法：投影实测力到命令方向，通过旋钮回馈阻力并控制推进量；同一专家分别采集两种接口示范，微调仿真预训练的策略。
- 实验或发布证据：表 I 的 9 种实物条件各测试 20 次；两种 BC 分别用同一专家 30 条成功示范，示教只含 Round-8 高摩擦、单位置。高摩擦三个圆柱成功率 80/70/85%，SpaceMouse 对照 65/45/55%。策略卡滞接触比例下降 40% 并非成功率多 40 个点。
- 边界：一自由度反馈不等于完整力旋量回放。仓库提供硬件／ROS 2 桥接，不应未经验证直接复制设备限值。
