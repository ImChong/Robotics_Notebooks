# mangdangroboticsclub/mini_pupper

> 来源归档（repo）

- **标题：** Mini Pupper 4（MangDang）
- **类型：** repo
- **链接：** <https://github.com/mangdangroboticsclub/mini_pupper>
- **在线手册：** <https://minipupperdocs.readthedocs.io/en/latest/index.html>
- **入库日期：** 2026-12-10
- **核对范围：** `mangdangroboticsclub/mini_pupper`（`main` 分支）全库文件树与 `README.md`、`docs/actuator/MD-300-150/README.md`、`docs/software/README.md`、`docs/software/servo_sdk/README.md`、`docs/software/servo_studio/README.md`
- **通读：** 已完成
- **一句话说明：** Mini Pupper 总览入口仓库，汇集 MD-300-150 智能舵机规格、Fusion 360 模型入口及分布式软件/仿真/BSP 子仓库导航。
- **核对结论：** 本仓库本身仅托管项目文档、舵机参数说明与图像资源，不包含可直接编译或执行的固件/控制源码；可运行代码拆分为 `minipupper-4-mcu`（MCU 固件与舵机 SPI SDK）、`mini_pupper_ros`（ROS 2 Jazzy 与 micro-ROS 导航栈）、`mini_pupper_4_sim`（MuJoCo / NVIDIA Isaac RL 与 ONNX 导出）、`bam`（执行器摩擦建模）及 `mini_pupper_bsp` / `mini_pupper_2_bsp`。
- **沉淀到 wiki：** [`wiki/entities/mini-pupper.md`](../../wiki/entities/mini-pupper.md)
