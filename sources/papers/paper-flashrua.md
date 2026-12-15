# FlashRUA: Slow-Early, Fast-Late Robot-Use Agents via Amortized Action Queues, Quick Preemption, and Queue-Level RL

- **原始链接：** <https://arxiv.org/abs/2612.13580v3>
- **通读：** 已完成
- **核对范围：** 作者论文的方法、结果和评测边界。未执行评测或硬件实验。
- **证据边界：** v3 表 1 的三盘汉诺塔（MuJoCo Franka）中，同步多帧设置从 82 次唤醒降到 5 次、1708.7 秒降到 304.9 秒。 是特定配置的仿真墙钟，标题中的 physical 不是真机；正文所谓 0 ms 反射不等于实测硬件闭环材料。未核实公开实现。
- [对应详情](../../wiki/entities/paper-flashrua.md)
