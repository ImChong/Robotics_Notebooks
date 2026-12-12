# genisom_robot_sdk

> 来源归档（国内具身开源全景）

- **标题：** genisom_robot_sdk
- **类型：** repo
- **机构：** 智身科技
- **链接：** https://github.com/zsibot/genisom_robot_sdk
- **分类：** SDK/驱动
- **入库日期：** 2026-09-06
- **一句话说明：** 智身科技 开源项目 genisom_robot_sdk（SDK/驱动），见 [国内具身开源全景](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)。
- **沉淀到 wiki：** [`wiki/entities/cn-os-genisom-robot-sdk.md`](../../wiki/entities/cn-os-genisom-robot-sdk.md)

## 开源状态

- **固定提交的许可范围：** 固定快照根目录未找到许可，不由公开可见推断再分发授权。

## 对 wiki 的映射

- [wiki/entities/cn-os-genisom-robot-sdk.md](../../wiki/entities/cn-os-genisom-robot-sdk.md)

## 一手资料核对

- **固定快照：** [`e8f959a2`](https://github.com/zsibot/genisom_robot_sdk/tree/e8f959a22a6e5714bc299a551b45e1c182ac05c7)。
- **核对范围：** 仓库 README 及下列已核对文件，范围限本文所述入口、公开调用链和许可；较大实现文件仅核对相关接口和分支。未执行源码或连接硬件。
- **通读：** 已完成
- [`README.md`](https://github.com/zsibot/genisom_robot_sdk/blob/e8f959a22a6e5714bc299a551b45e1c182ac05c7/README.md)
- [`example/quick_start.cpp`](https://github.com/zsibot/genisom_robot_sdk/blob/e8f959a22a6e5714bc299a551b45e1c182ac05c7/example/quick_start.cpp)
- [`include/robot_sdk/sdk_client.hpp`](https://github.com/zsibot/genisom_robot_sdk/blob/e8f959a22a6e5714bc299a551b45e1c182ac05c7/include/robot_sdk/sdk_client.hpp)
- [`docs/en/sdk_network_en.md`](https://github.com/zsibot/genisom_robot_sdk/blob/e8f959a22a6e5714bc299a551b45e1c182ac05c7/docs/en/sdk_network_en.md)

- **源码要点：** 示例先注册 IDataCallback，再 Connect；连接成功后读取设备信息并在窗口内等待状态，未收到时报告警告。 示例通过 OnRobotStateData 回调检查首帧；代码设定最长 5 秒观察窗口，它不是网络实时性指标。
- **验证边界：** 本页核对客户端公开接口，未验证实机网络、后续型号覆盖或底层协议的闭环时延。
