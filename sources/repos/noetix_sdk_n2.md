# noetix_sdk_n2

> 来源归档（国内具身开源全景）

- **标题：** noetix_sdk_n2
- **类型：** repo
- **机构：** 松延动力
- **链接：** https://github.com/Noetix-Robotics/noetix_sdk_n2
- **分类：** SDK/驱动
- **入库日期：** 2026-09-06
- **一句话说明：** 松延动力 开源项目 noetix_sdk_n2（SDK/驱动），见 [国内具身开源全景](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)。
- **沉淀到 wiki：** [`wiki/entities/cn-os-noetix-sdk-n2.md`](../../wiki/entities/cn-os-noetix-sdk-n2.md)

## 开源状态

- **固定提交的许可范围：** 根目录 BSD 3-Clause，未审计预编译库。

## 对 wiki 的映射

- [wiki/entities/cn-os-noetix-sdk-n2.md](../../wiki/entities/cn-os-noetix-sdk-n2.md)

## 一手资料核对

- **固定快照：** [`bdd7268b`](https://github.com/Noetix-Robotics/noetix_sdk_n2/tree/bdd7268bd6ebb83c824786e31702d4a273936860)。
- **核对范围：** 仓库 README 及下列已核对文件，范围限本文所述入口、公开调用链和许可；较大实现文件仅核对相关接口和分支。未执行源码或连接硬件。
- **通读：** 已完成
- [`README.md`](https://github.com/Noetix-Robotics/noetix_sdk_n2/blob/bdd7268bd6ebb83c824786e31702d4a273936860/README.md)
- [`include/lowcontroller.h`](https://github.com/Noetix-Robotics/noetix_sdk_n2/blob/bdd7268bd6ebb83c824786e31702d4a273936860/include/lowcontroller.h)
- [`include/highcontroller.h`](https://github.com/Noetix-Robotics/noetix_sdk_n2/blob/bdd7268bd6ebb83c824786e31702d4a273936860/include/highcontroller.h)
- [`examples/cpp/example_low.cpp`](https://github.com/Noetix-Robotics/noetix_sdk_n2/blob/bdd7268bd6ebb83c824786e31702d4a273936860/examples/cpp/example_low.cpp)
- [`examples/cpp/example_high.cpp`](https://github.com/Noetix-Robotics/noetix_sdk_n2/blob/bdd7268bd6ebb83c824786e31702d4a273936860/examples/cpp/example_high.cpp)
- [`LICENSE`](https://github.com/Noetix-Robotics/noetix_sdk_n2/blob/bdd7268bd6ebb83c824786e31702d4a273936860/LICENSE)

- **源码要点：** 仓库提供 LowController 关节接口和回调，以及不同入口的高层例程；依赖预编译库驱动设备通信。 对照 lowcontroller.h 的 set_joint 声明与硬件状态回调，不从 E1 或其他模型推断关节枚举。
- **验证边界：** 仅验证接口签名与例程，未审计 DDS 内部实现、芯片固件或实机策略表现。
