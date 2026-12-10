# guanboang/PoloMan：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/guanboang/PoloMan
- **入库日期：** 2026-12-10
- **核对范围：** 上游仓库主页与 `d50789dd4f1326f12bf651b6d84fdb868569b2e7` 提交下的 `Readme.md`、`MagChallenge/MagChallenge.ino`、`MagChallenge/motors.h` 与 `MatlabCode/Following.m`。
- **通读：** 已完成
- **核对的提交：** `d50789dd4f1326f12bf651b6d84fdb868569b2e7`
- **README：** https://github.com/guanboang/PoloMan/blob/d50789dd4f1326f12bf651b6d84fdb868569b2e7/Readme.md
- **核对结论：** 该仓库（MIT 许可）记录了基于 Pololu 3Pi+ 轮式机器人的内置三轴磁力计（LIS3MDL）实现磁性物体捕获与一维定距跟随控制的嵌入式实验工程。固件主入口 `MagChallenge/MagChallenge.ino` 在 `setup()` 中采样 50 组磁力计基线均值并初始化 `Motors_c`（`motors.h` 驱动左右 PWM 与方向引脚），在 `loop()` 中通过 X 轴磁场变化阈值触发锁定目标，并以比例控制输出左右电机速度以维持距离；`Data collection/`、`Same point the result each min/` 与 `MatlabCode/` 分别用于磁力计采集与实验结果绘图。
- [Readme.md](https://github.com/guanboang/PoloMan/blob/d50789dd4f1326f12bf651b6d84fdb868569b2e7/Readme.md)
- [MagChallenge/MagChallenge.ino](https://github.com/guanboang/PoloMan/blob/d50789dd4f1326f12bf651b6d84fdb868569b2e7/MagChallenge/MagChallenge.ino)
- [MagChallenge/motors.h](https://github.com/guanboang/PoloMan/blob/d50789dd4f1326f12bf651b6d84fdb868569b2e7/MagChallenge/motors.h)
- [MatlabCode/Following.m](https://github.com/guanboang/PoloMan/blob/d50789dd4f1326f12bf651b6d84fdb868569b2e7/MatlabCode/Following.m)
