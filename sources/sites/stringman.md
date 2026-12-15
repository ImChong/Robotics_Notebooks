# Stringman 官方资料

- **核对范围：** 官方产品页、文档首页、使用和安装指南、Arpeggio 锚点与夹爪构建、打印指南、Downloads、System Architecture、MCP Guide；核对硬件、安装限制、许可与控制链。
- **通读：** 已完成
- **类型：** 官方产品页及技术文档
- **项目：** https://neufangled.com/stringman
- **技术文档：** https://neufangled.com/docs/
- **使用指南：** https://neufangled.com/docs/usage_guide/
- **代码：** https://github.com/nhnifong/cranebot3-firmware
- **入库日期：** 2026-11-01
- **对应实体：** [Stringman](../../wiki/entities/stringman.md)

官方描述 Arpeggio 为四线悬挂式房间尺度平台，两个对角主动锚点加两个被动导环；末端有夹爪、相机、IMU 和测距。标称动态负载 2 kg，受高度和速度影响。抓取、运送以外，还支持游戏手柄遥操作及 LeRobot 示范采集。产品页显示成品 795 美元，价格和配置可能变化。

官方文档称系统仍为公开原型，尚无自动避障。产品页对最大房间尺寸的不同位置给出 10×10 m 与约 8×8×3 m 两种口径，选型须按实际空间与厂家确认。运动控制器需外部计算机，本地 AI 推理需加速硬件。

## Arpeggio 硬件与安装文档

- [安装与标定](https://neufangled.com/docs/arp_install_guide/)以两个对角主动锚点和两个导环界定工作区，用地面图纸标记标定相机与锚点。
- [锚点](https://neufangled.com/docs/arpeggio_anchor_build_guide/)与[夹爪](https://neufangled.com/docs/arpeggio_gripper_build_guide/)指南区分卷线器、标记、相机与末端传感部件。硬件设计文件、BOM 和打印指南集中在[下载页](https://neufangled.com/docs/downloads/)，该页标注 CERN-OHL-W 2.0 与免责附文。
- [系统架构](https://neufangled.com/docs/system_architecture/)区分主机到组件的连接、遥测与控制协议、视觉流以及动作/数据收集工作流。控制器融合视觉与绳长，计算每根线的速度，组件自己管理设备反馈。
- [MCP 指南](https://neufangled.com/docs/mcp_guide/)给出可选的本机接口。项目页与指南仍将此系统列作原型。
