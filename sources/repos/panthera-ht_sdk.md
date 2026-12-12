# Panthera-HT_SDK

> 来源归档（国内具身开源全景）

- **标题：** Panthera-HT_SDK
- **类型：** repo
- **机构：** 高擎机电
- **链接：** https://github.com/HighTorque-Robotics/Panthera-HT_SDK
- **分类：** SDK/驱动
- **入库日期：** 2026-09-06
- **一句话说明：** 高擎机电 开源项目 Panthera-HT_SDK（SDK/驱动），见 [国内具身开源全景](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)。
- **沉淀到 wiki：** [`wiki/entities/cn-os-panthera-ht-sdk.md`](../../wiki/entities/cn-os-panthera-ht-sdk.md)

## 开源状态

- **固定提交的许可范围：** 根目录 MIT；外部设备固件独立核对。

## 对 wiki 的映射

- [wiki/entities/cn-os-panthera-ht-sdk.md](../../wiki/entities/cn-os-panthera-ht-sdk.md)

## 一手资料核对

- **固定快照：** [`7c506f88`](https://github.com/HighTorque-Robotics/Panthera-HT_SDK/tree/7c506f88155109eccb156287b4a1263f5e8b8ed0)。
- **核对范围：** 仓库 README 及下列已核对文件，范围限本文所述入口、公开调用链和许可；较大实现文件仅核对相关接口和分支。未执行源码或连接硬件。
- **通读：** 已完成
- [`README.md`](https://github.com/HighTorque-Robotics/Panthera-HT_SDK/blob/7c506f88155109eccb156287b4a1263f5e8b8ed0/README.md)
- [`panthera_python/README.md`](https://github.com/HighTorque-Robotics/Panthera-HT_SDK/blob/7c506f88155109eccb156287b4a1263f5e8b8ed0/panthera_python/README.md)
- [`panthera_python/scripts/1_moveJ_control.py`](https://github.com/HighTorque-Robotics/Panthera-HT_SDK/blob/7c506f88155109eccb156287b4a1263f5e8b8ed0/panthera_python/scripts/1_moveJ_control.py)
- [`panthera_python/scripts/Panthera_lib/Panthera.py`](https://github.com/HighTorque-Robotics/Panthera-HT_SDK/blob/7c506f88155109eccb156287b4a1263f5e8b8ed0/panthera_python/scripts/Panthera_lib/Panthera.py)
- [`panthera_python/src/bindings.cpp`](https://github.com/HighTorque-Robotics/Panthera-HT_SDK/blob/7c506f88155109eccb156287b4a1263f5e8b8ed0/panthera_python/src/bindings.cpp)
- [`LICENSE`](https://github.com/HighTorque-Robotics/Panthera-HT_SDK/blob/7c506f88155109eccb156287b4a1263f5e8b8ed0/LICENSE)

- **源码要点：** 关节示例经 Python 包调用绑定的 C++ 对象；本页旧时序以这条入口为范围。 被核对的脚本在动作前请求刷新电机状态，使用弧度位置，按 duration 设定 moveJ。示例调用阻塞选项不意味着实际所有关节严格同步到达。
- **验证边界：** 未验证全部 C++ 例程，也未上机测量通信时延或控制精度。
