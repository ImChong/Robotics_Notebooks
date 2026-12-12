# FastUMI_Camera：固定原文核对

- **类型：** 官方仓库
- **固定一手入口：** <https://github.com/LumosRobot/FastUMI_Camera/blob/16afe0f51c63d9bfe60317f4af25889c036b4d11/README.md> · <https://github.com/LumosRobot/FastUMI_Camera/blob/16afe0f51c63d9bfe60317f4af25889c036b4d11/FastUMI_Camera_Steam/readimage.py>
- **核对范围：** 公开相机 SDK 前置和用户指南、V4L2 采集脚本全文件、标定程序边界。
- **通读：** 已完成

公开 readimage.py 用 V4L2 请求 YU12，再把 I420 平面缓冲转为 BGR；100 fps 是配置目标，不是实测，驱动可能忽略缓冲区设定。

标定使用预编译程序，私有标定实现与采集延迟未复核；未连接设备或运行程序。
