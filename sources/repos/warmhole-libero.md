# warmhole-libero：官方实现

- **官方仓库：** https://github.com/xtli12/WarmHole
- **核对日期：** 2026-11-30
- **源码版本：** main（公开仓库）
- **核对范围：** 官方 README 的运行入口、主评测程序、关键算法入口及输出协议；未执行 GPU 推理或仿真。
- **通读：** 已完成

`code/bh_server.py` 承载 openpi 策略，`code/bh_client.py` 以 `wormhole2` 评测论文方法；`code/wormhole.py` 实现最优传输与入口选择，`code/build_library2.py` 构筑入口状态库。README 的 `wormhole` 是另一动作桥基线。
