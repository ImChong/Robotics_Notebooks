# commanderfun/STS3215：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/commanderfun/STS3215
- **入库日期：** 2026-12-10
- **核对范围：** 上游仓库主页与 `fc359b0f0c70732fb957563b40650b6b3543cf2d` 提交下的 `README.md`、`CLAUDE.md`、`REGISTER_REFERENCE.md`、`TUTORIAL_SERVO_CLASS.md`、`TUTORIAL_TELEOPERATION.md`、`TUTORIAL_DAISY_CHAIN.md`、`servo.py`、`tests/README.md`、`tests/common.py`、`tests/test_part1_lowlevel.py` 与 `tests/test_part2_servo_class.py`。
- **通读：** 已完成
- **核对的提交：** `fc359b0f0c70732fb957563b40650b6b3543cf2d`
- **README：** https://github.com/commanderfun/STS3215/blob/fc359b0f0c70732fb957563b40650b6b3543cf2d/README.md
- **维护方短描述：** A multi-part tutorial for controlling the Feetech STS3215 servo (12V-30kg or 7.4V-19kg torque model) with Python and a Waveshare Serial
- **文档段落：** Hardware Requirements、Environment Setup、Tutorial Steps (Part 1-4)、Register Address Reference、Self-test scripts
- **核对结论：** 该仓库（MIT 许可）面向 Feetech STS3215 串行总线舵机与 Waveshare 驱动板，提供分步 Python 控制教程、寄存器速查表（基于固件 3.10 实测默认值）、3D 打印测试支架 STL 文件及硬件自测脚本。代码以 `ftservo-python-sdk`（导入 `scservo_sdk.sms_sts` 与 `PortHandler`，波特率 1 Mbps、位置范围 0–4095）为基础，并在 `servo.py` 中封装高层 `Servo` 类（支持端口自动发现、同端口共享总线连接、位置/轮式模式控制、遥操作镜像与菊花链多舵机控制）。测试目录 `tests/` 包含无硬件单元测试 `test_unit.py` 与 Part 1–4 硬件验证脚本；硬件供电需按 12V 与 7.4V 舵机型号严格匹配外部电源，驱动板不降压。
- [README.md](https://github.com/commanderfun/STS3215/blob/fc359b0f0c70732fb957563b40650b6b3543cf2d/README.md)
- [servo.py](https://github.com/commanderfun/STS3215/blob/fc359b0f0c70732fb957563b40650b6b3543cf2d/servo.py)
- [REGISTER_REFERENCE.md](https://github.com/commanderfun/STS3215/blob/fc359b0f0c70732fb957563b40650b6b3543cf2d/REGISTER_REFERENCE.md)
- [tests/test_part2_servo_class.py](https://github.com/commanderfun/STS3215/blob/fc359b0f0c70732fb957563b40650b6b3543cf2d/tests/test_part2_servo_class.py)
