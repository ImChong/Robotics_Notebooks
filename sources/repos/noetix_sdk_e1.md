# noetix_sdk_e1

> 来源归档（国内具身开源全景）

- **标题：** noetix_sdk_e1
- **类型：** repo
- **机构：** 松延动力
- **链接：** https://github.com/Noetix-Robotics/noetix_sdk_e1
- **分类：** SDK/驱动
- **入库日期：** 2026-09-06
- **一句话说明：** 松延动力 开源项目 noetix_sdk_e1（SDK/驱动），见 [国内具身开源全景](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)。
- **沉淀到 wiki：** [`wiki/entities/cn-os-noetix-sdk-e1.md`](../../wiki/entities/cn-os-noetix-sdk-e1.md)

## 开源状态

- **固定提交的许可范围：** 根目录 BSD 3-Clause；未审计预编译库。

## 对 wiki 的映射

- [wiki/entities/cn-os-noetix-sdk-e1.md](../../wiki/entities/cn-os-noetix-sdk-e1.md)

## 一手资料核对

- **固定快照：** [`3055bdc6`](https://github.com/Noetix-Robotics/noetix_sdk_e1/tree/3055bdc644f61caf948d935ee274c5c48703c24f)。
- **核对范围：** 仓库 README 及下列已核对文件，范围限本文所述入口、公开调用链和许可；较大实现文件仅核对相关接口和分支。未执行源码或连接硬件。
- **通读：** 已完成
- [`README.md`](https://github.com/Noetix-Robotics/noetix_sdk_e1/blob/3055bdc644f61caf948d935ee274c5c48703c24f/README.md)
- [`include/lowcontroller.h`](https://github.com/Noetix-Robotics/noetix_sdk_e1/blob/3055bdc644f61caf948d935ee274c5c48703c24f/include/lowcontroller.h)
- [`examples/cpp/example_low.cpp`](https://github.com/Noetix-Robotics/noetix_sdk_e1/blob/3055bdc644f61caf948d935ee274c5c48703c24f/examples/cpp/example_low.cpp)
- [`include/highcontroller.h`](https://github.com/Noetix-Robotics/noetix_sdk_e1/blob/3055bdc644f61caf948d935ee274c5c48703c24f/include/highcontroller.h)
- [`LICENSE`](https://github.com/Noetix-Robotics/noetix_sdk_e1/blob/3055bdc644f61caf948d935ee274c5c48703c24f/LICENSE)

- **源码要点：** 低层例程围绕 LowController 接口读取状态、组织命令；执行细节由预编译库和机器人控制器完成。 LowController 的公开签名以 24 项 MotorCmd 数组下发关节命令，硬件状态与手部状态通过各自回调接口订阅。
- **验证边界：** 源码中可核查的头文件和例程不等于开放所有控制器实现，也没有实机认证或性能测量。
