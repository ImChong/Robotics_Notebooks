# USB-LiDAR-VL53L9

- **标题：** USB-C LiDAR Node (VL53L9)
- **类型：** repo
- **代码：** <https://github.com/RemiFM/USB-LiDAR-VL53L9>
- **版本：** [39a2dd4](https://github.com/RemiFM/USB-LiDAR-VL53L9/tree/39a2dd4e7c7c7ae66775648af1e4133274bc5a8b)
- **许可：** 电路与仓库自有代码 MIT；第三方组件分别授权，ST 的深度转换库受 SLA0111 约束。
- **入库日期：** 2026-12-01
- **核对范围：** 根 README、固件与浏览器应用手册、USB 数据格式、STM32 入口、Web Serial、包解析、校准和深度处理入口、许可证。
- **通读：** 已完成
- **沉淀到 wiki：** [USB-LiDAR-VL53L9](../../wiki/entities/usb-lidar-vl53l9.md)

仓库提供硬件设计、生产文件、固件、USB CDC 协议及浏览器查看器。厂商数据表和项目实测分开：54×42 区、5 cm–8.8 m 与 55°×42° 是项目援引的器件规格，约 35 fps、IMU 120 Hz 及约 520 kB/s 是上游在指定配置下报告的测量。板上输出原始雷达帧，主机使用工厂标定和 ST 处理库换算深度。
