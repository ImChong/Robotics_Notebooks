# pika_sdk

> 来源归档（国内具身开源全景）

- **标题：** pika_sdk
- **类型：** repo
- **机构：** 松灵机器人
- **链接：** https://github.com/agilexrobotics/pika_sdk
- **分类：** SDK/驱动
- **入库日期：** 2026-09-06
- **一句话说明：** 松灵机器人 开源项目 pika_sdk（SDK/驱动），见 [国内具身开源全景](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)。
- **沉淀到 wiki：** [`wiki/entities/cn-os-pika-sdk.md`](../../wiki/entities/cn-os-pika-sdk.md)

## 开源状态

- **固定提交的许可范围：** 根目录为 LGPL v3 文本，依赖条款独立核对。

## 对 wiki 的映射

- [wiki/entities/cn-os-pika-sdk.md](../../wiki/entities/cn-os-pika-sdk.md)

## 一手资料核对

- **固定快照：** [`902b476d`](https://github.com/agilexrobotics/pika_sdk/tree/902b476df86c7f140b98dde6254c5d491e002c6a)。
- **核对范围：** 仓库 README 及下列已核对文件，范围限本文所述入口、公开调用链和许可；较大实现文件仅核对相关接口和分支。未执行源码或连接硬件。
- **通读：** 已完成
- [`README.md`](https://github.com/agilexrobotics/pika_sdk/blob/902b476df86c7f140b98dde6254c5d491e002c6a/README.md)
- [`examples/sense_control_gripper.py`](https://github.com/agilexrobotics/pika_sdk/blob/902b476df86c7f140b98dde6254c5d491e002c6a/examples/sense_control_gripper.py)
- [`pika/sense.py`](https://github.com/agilexrobotics/pika_sdk/blob/902b476df86c7f140b98dde6254c5d491e002c6a/pika/sense.py)
- [`pika/serial_comm.py`](https://github.com/agilexrobotics/pika_sdk/blob/902b476df86c7f140b98dde6254c5d491e002c6a/pika/serial_comm.py)
- [`pika/gripper.py`](https://github.com/agilexrobotics/pika_sdk/blob/902b476df86c7f140b98dde6254c5d491e002c6a/pika/gripper.py)
- [`LICENSE`](https://github.com/agilexrobotics/pika_sdk/blob/902b476df86c7f140b98dde6254c5d491e002c6a/LICENSE)

- **源码要点：** 示例分别建立两条串口；采集端解码测量，应用逻辑根据开合数据算出输入后再交给 Gripper。Sense 另有鱼眼、深度相机和追踪器入口。
- **验证边界：** 仅核对样例端的数据链路；不是共享时钟证明，不报告重定向生成数据的质量。
