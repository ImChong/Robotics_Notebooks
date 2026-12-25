# PrintTac：可复刻磁触觉指尖与无线UMI采集 · 官方源码与发布核对

- **原文：** <https://github.com/Inception3D/PrintTac>
- **通读：** 已完成
- **核对范围：** 官方README、实际入口、相关模型/数据或硬件/采集模块、许可与发布边界；非完整环境运行。
- **项目页：** <https://peppasaur.github.io/PrintTac/>

固定实际仓0f8ce8f，MIT根许可；论文主页与Inception3D硬件指南分别提供。`guide/prints/*.3mf`、iOS 17+ Xcode/XcodeGen、桌面Python3.12 `printtac.py` 监控/上传/导出。实际ASKN v1 96字节小端：magic、sequence、mcu_time_us、5×(t,x,y,z)，左右UDP5557/5562、DHCP网关。iPhone独立保存MP4、pose.csv、magnetic_right/left.csv和manifest，离线export-zarr校准与对齐。`export_capture_to_zarr.py` 未检测aruco_gripper.csv时gripper width=0警告，必须审查有效宽度；动作取下一观察帧，非论文策略本身。

仅2力估计样本实例及每组10次任务，不能推断批量产线容差。长期疲劳、漂移、磁干扰及尺寸仍待验证。仓库含采集、硬件指南与打印件，但传感固件、力估计训练模型和策略训练/部署独立组件未见提供；未制造/实机验证。

- [关联论文节点](../../wiki/entities/paper-printtac.md)
