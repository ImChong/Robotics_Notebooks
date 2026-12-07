# Unified Teleop XR（UTXR）官方源码与接收协议

- **类型：** Unity OpenXR 输入 / ROS 2 集成
- **维护者：** Bingru Li（GitHub：LiBinZyu），独立维护者
- **源码：** [官方仓库](https://github.com/LiBinZyu/unified-teleop-xr) · [固定版本 e09de9b](https://github.com/LiBinZyu/unified-teleop-xr/tree/e09de9b4fe7fe60af566078cfd6b8b5b8a96658e)
- **发布：** [Releases](https://github.com/LiBinZyu/unified-teleop-xr/releases)，有 Meta Quest、PICO APK；固定源码提交与已发 APK 不假定完全一致。
- **许可：** 自有代码 MIT；Cyclone DDS、Unity 样例和 Final IK 等遵各自条款，见 [第三方说明](https://github.com/LiBinZyu/unified-teleop-xr/blob/e09de9b4fe7fe60af566078cfd6b8b5b8a96658e/THIRD_PARTY_NOTICES.md)。
- **核对范围：** 固定提交的中英文官方说明、话题和 QoS、设备与发布限制、Unity 发布 UI/路由/会话/传输、内置诊断订阅器。
- **通读：** 已完成

XRPublishingUIController 根据本地网卡和订阅端 IPv4 生成配置，调用 XRInputDdsRouter.StartPublishing。会话按启用通道采集和发布；XRCycloneDdsTransport.Write 处理可选坐标变换，再交给 CycloneDDS 原生接口。全身追踪在官方预编译 APK 默认关闭。

运行仓库接收诊断器的四项 Node.js 协议夹具，涉及 Joy、手关节、姿态可用性和全身数组偏移。未安装头显应用、实测 DDS 网络或接机器人。

- 对应实体：[Unified Teleop XR](../../wiki/entities/unified-teleop-xr.md)。
