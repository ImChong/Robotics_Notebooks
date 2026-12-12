# motor-sdk

> 来源归档（国内具身开源全景）

- **标题：** motor-sdk
- **类型：** repo
- **机构：** 达妙科技
- **链接：** https://github.com/dmBots/motor-sdk
- **分类：** SDK/驱动
- **入库日期：** 2026-09-06
- **一句话说明：** 达妙科技 开源项目 motor-sdk（SDK/驱动），见 [国内具身开源全景](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)。
- **沉淀到 wiki：** [`wiki/entities/cn-os-motor-sdk.md`](../../wiki/entities/cn-os-motor-sdk.md)

## 开源状态

- **固定提交的许可范围：** 只核到 u2can 子目录 MIT，未发现根目录许可，不能推及所有子项目。

## 对 wiki 的映射

- [wiki/entities/cn-os-motor-sdk.md](../../wiki/entities/cn-os-motor-sdk.md)

## 一手资料核对

- **固定快照：** [`0b2ede45`](https://github.com/dmBots/motor-sdk/tree/0b2ede457bdbf0882e29ab9958ab8fda047b7f4a)。
- **核对范围：** 仓库 README 及下列已核对文件，范围限本文所述入口、公开调用链和许可；较大实现文件仅核对相关接口和分支。未执行源码或连接硬件。
- **通读：** 已完成
- [`README.md`](https://github.com/dmBots/motor-sdk/blob/0b2ede457bdbf0882e29ab9958ab8fda047b7f4a/README.md)
- [`Python例程/u2can/USAGE.md`](https://github.com/dmBots/motor-sdk/blob/0b2ede457bdbf0882e29ab9958ab8fda047b7f4a/Python%E4%BE%8B%E7%A8%8B/u2can/USAGE.md)
- [`Python例程/u2can/DM_CAN.py`](https://github.com/dmBots/motor-sdk/blob/0b2ede457bdbf0882e29ab9958ab8fda047b7f4a/Python%E4%BE%8B%E7%A8%8B/u2can/DM_CAN.py)
- [`Python例程/u2can/DM_Motor_Test.py`](https://github.com/dmBots/motor-sdk/blob/0b2ede457bdbf0882e29ab9958ab8fda047b7f4a/Python%E4%BE%8B%E7%A8%8B/u2can/DM_Motor_Test.py)
- [`Python例程/u2can/LICENSE`](https://github.com/dmBots/motor-sdk/blob/0b2ede457bdbf0882e29ab9958ab8fda047b7f4a/Python%E4%BE%8B%E7%A8%8B/u2can/LICENSE)

- **源码要点：** u2can Python 示例把发送、帧编码和状态解析分在工具类与测试脚本中。
- **验证边界：** 示例不能保证其他转接器、固件或总线负载下的时延。
