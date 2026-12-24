# USB-LiDAR-VL53L9

- **标题：** USB-C LiDAR Node (VL53L9)
- **类型：** repo
- **代码：** <https://github.com/RemiFM/USB-LiDAR-VL53L9>
- **版本：** [ba859fc](https://github.com/RemiFM/USB-LiDAR-VL53L9/tree/ba859fc2532783c2bff23a17267c933cf14fe245)（2026-12-24 核对；上一版本 [39a2dd4](https://github.com/RemiFM/USB-LiDAR-VL53L9/tree/39a2dd4e7c7c7ae66775648af1e4133274bc5a8b)，两者之间仅 README 更新）
- **许可：** 电路与仓库自有代码 MIT；第三方组件分别授权，ST 的深度转换库受 SLA0111 约束。
- **入库日期：** 2026-12-01
- **核对范围：** 根 README、固件与浏览器应用手册、USB 数据格式、STM32 入口、Web Serial、包解析、校准和深度处理入口、许可证；本次复核硬件 BOM 与生产文件清单、协议头、传感器采集、时间戳、队列与状态、WASM 转换、录制回放、检查脚本及第三方验证文档。
- **通读：** 已完成
- **沉淀到 wiki：** [USB-LiDAR-VL53L9](../../wiki/entities/usb-lidar-vl53l9.md)

仓库提供硬件设计、生产文件、固件、USB CDC 协议及浏览器查看器。厂商数据表和项目实测分开：54×42 区、5 cm–8.8 m 与 55°×42° 是项目援引的器件规格，约 35 fps、IMU 120 Hz 及约 520 kB/s 是上游在指定配置下报告的测量。板上输出原始雷达帧，主机使用工厂标定和 ST 处理库换算深度。


## 一手材料定位与阅读边界

- 作者完整根 README、固件和应用 README 已核对；自有主要运行链源码包括 `firmware/main.c`、`app/{app,lidar,imu,protocol,proto_tx,timebase}`、`tools/stream_check.py`、应用的 `transport/serial.ts`、`protocol/binary.ts`、`processing/{lidar,mounting,orientation}.ts`、`logging/{recorder,playback}.ts` 与 `wasm/l9_bridge.c`。核对 BOM、Gerber 清单、PCB/原理图与装配文件存在性；未验证 CAD 电气规则或通读全部生成文件、第三方驱动。
- ST [最新 VL53L9CX 数据表](https://www.st.com/resource/en/datasheet/vl53l9cx.pdf) Rev 9（2026-10，50 页）；项目内附 Rev 7（2026-07）。本次查阅相关规格、功能、接口和测距章节及表 9、21–24、27，不标为整份数据表通读；[IMU 数据表](https://www.st.com/resource/en/datasheet/lsm6dsv16bx.pdf) DS13771 Rev 4 的功能和量程，以及 [MCU 产品页](https://www.st.com/en/microcontrollers-microprocessors/stm32c552ke.html) 的存储、时钟和 USB 特性均有对应原始资料。
- ST 深度转换组件的 SLA0111 许可证已核对，限制与 ST 光学传感器配套使用并规定再分发声明；TinyUSB 为 MIT，VL53L9 驱动为 BSD-3-Clause。不能将整个依赖栈概括为 MIT。
- [Rau7han 第三方实现](https://github.com/Rau7han/VL53L9-UNO-Q-LiDAR) README 与 [验证文档](https://github.com/Rau7han/VL53L9-UNO-Q-LiDAR/blob/main/docs/VALIDATION.md) 说明早期硬件流 35–36 fps，2026-11-02 的打包未重复真机实验。不是原项目性能测量。作者引用的 Laan Labs iPhone/ARKit 演示未能直接播放核对，不归为原项目 SLAM 能力。
- 本次未连接实板、刷写或重复运行性能测试；原项目上次应用构建通过保留为 2026-12-02 的历史记录。
