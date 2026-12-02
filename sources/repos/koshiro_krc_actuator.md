# KRC Actuator：作者仓库与四足用执行器台架演示

- **作者：** Koshiro Robot Creator
- **官方仓库：** [KoshiroRobot/KRC-Actuator](https://github.com/KoshiroRobot/KRC-Actuator)
- **核对版本：** [5abb8482171ed2bd76223d1bfe3baabb3d0889c9](https://github.com/KoshiroRobot/KRC-Actuator/tree/5abb8482171ed2bd76223d1bfe3baabb3d0889c9)
- **作者视频：** [I Built 12 Actuators for My Robot Dog](https://www.youtube.com/watch?v=Y_6SMIFWOcY)
- **许可：** [仓库根目录 MIT](https://github.com/KoshiroRobot/KRC-Actuator/blob/5abb8482171ed2bd76223d1bfe3baabb3d0889c9/LICENSE)，按现状提供；STM32 工程中的第三方文件应按各自文件声明处理。
- **核对范围：** 读完固定版本 README、根许可证、作者视频英文字幕（全片 12:23），查看 STEP 压缩包目录、KRC FOC v2.6 制板资料与 STM32G431 工程文件，核对 Python 主机 CAN 编解码及 STM32 的接收、ADC、FOC 和反馈路径。未刷写固件，未在电机或整机上复做测试。
- **通读：** 已完成

## 官方材料索引

| 路径 | 核对内容 |
|---|---|
| [cad/](https://github.com/KoshiroRobot/KRC-Actuator/tree/5abb8482171ed2bd76223d1bfe3baabb3d0889c9/cad) | ZIP 内含整套执行器 STEP；不是整机的 CAD 包 |
| [pcb/](https://github.com/KoshiroRobot/KRC-Actuator/tree/5abb8482171ed2bd76223d1bfe3baabb3d0889c9/pcb) | EAGLE 原理图、板图、PDF 原理图，以及 Gerber、物料表和贴片坐标 |
| [firmware/](https://github.com/KoshiroRobot/KRC-Actuator/tree/5abb8482171ed2bd76223d1bfe3baabb3d0889c9/firmware) | STM32CubeIDE 工程、HEX/BIN；`Core/Src/main.c` 包含 CAN、阻抗控制及电流闭环 |
| [host/](https://github.com/KoshiroRobot/KRC-Actuator/tree/5abb8482171ed2bd76223d1bfe3baabb3d0889c9/host) | Raspberry Pi / SocketCAN 主机工具、GUI、标定与热辨识脚本；不是整机步态控制器 |

## 作者演示口径

- [0:39](https://www.youtube.com/watch?v=Y_6SMIFWOcY&t=39s)：叠装结构让 12 套更易重复装配；供电与控制信号均可链式布线；不把驱动板、塑料减速器置于定子中心，以装配便利性换体积。
- [5:45](https://www.youtube.com/watch?v=Y_6SMIFWOcY&t=345s)：裸电机最高转速约 63 rad/s，演示在台架电源 7.1 A 限流条件下测得峰值约 1.96 N·m。电源限流不是绕组相电流额定值。
- [6:04](https://www.youtube.com/watch?v=Y_6SMIFWOcY&t=364s) 与 [8:33](https://www.youtube.com/watch?v=Y_6SMIFWOcY&t=513s)：9:1 摆线减速器；组合后最高转速约为裸电机的 1/9，可反驱并保留些许齿隙。峰值扭矩约为理想传动估算的六成；按裸电机数据折算约 10.6 N·m，不能当作额定连续扭矩或全工况效率。
- [11:52](https://www.youtube.com/watch?v=Y_6SMIFWOcY&t=712s)：展示完成 12 台执行器；作者把单腿和整机组装、测试列为后续工作。

- **知识页：** [KRC Actuator](../../wiki/entities/krc-actuator.md)
