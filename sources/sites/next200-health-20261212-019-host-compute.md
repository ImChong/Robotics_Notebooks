# 开源人形机器人“大脑” (主控电脑) 选型：一手资料核对

- **类型：** guide
- **固定原文或官方入口：** [NVIDIA Jetson Orin](https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-orin/)、[ASUS NUC 14 Pro Tech Specs](https://www.asus.com/us/displays-desktops/nucs/nuc-mini-pcs/asus-nuc-14-pro/techspec/)、[Rockchip RK3588](https://www.rock-chips.com/a/en/products/RK35_Series/2022/0926/1660.html)、[ros2_control Controller Manager](https://control.ros.org/master/doc/ros2_control/controller_manager/doc/userdoc.html)
- **核对范围：** 本库选型页重写范围：三类代表产品的原厂规格和 ros2_control 官方 Determinism 小节。原来的通用硬件索引仍是背景，不作为通读证明。
- **通读：** 已完成

RK3588 的 NPU 峰值指标不代表完整策略时延；NUC 的 2.5GbE 与 RJ45 数须按整机规格确认；Orin 模组和开发套件不能混用网络/功耗表；控制调度还受实时线程与负载影响。未运行跨平台基准。
