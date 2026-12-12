# pymycobot

> 来源归档（国内具身开源全景）

- **标题：** pymycobot
- **类型：** repo
- **机构：** 大象机器人
- **链接：** https://github.com/elephantrobotics/pymycobot
- **分类：** 工程与工具
- **入库日期：** 2026-09-06
- **一句话说明：** 大象机器人 开源项目 pymycobot（工程与工具），见 [国内具身开源全景](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)。
- **沉淀到 wiki：** [`wiki/entities/cn-os-pymycobot.md`](../../wiki/entities/cn-os-pymycobot.md)

## 开源状态

- **固定提交的许可范围：** 根目录 MIT；不代表机械臂固件也使用 MIT。

## 对 wiki 的映射

- [wiki/entities/cn-os-pymycobot.md](../../wiki/entities/cn-os-pymycobot.md)

## 一手资料核对

- **固定快照：** [`44d7fb1c`](https://github.com/elephantrobotics/pymycobot/tree/44d7fb1c34e1d6c3924ec86617e8f9637f449074)。
- **核对范围：** 仓库 README 及下列已核对文件，范围限本文所述入口、公开调用链和许可；较大实现文件仅核对相关接口和分支。未执行源码或连接硬件。
- **通读：** 已完成
- [`README.md`](https://github.com/elephantrobotics/pymycobot/blob/44d7fb1c34e1d6c3924ec86617e8f9637f449074/README.md)
- [`pymycobot/mycobot280.py`](https://github.com/elephantrobotics/pymycobot/blob/44d7fb1c34e1d6c3924ec86617e8f9637f449074/pymycobot/mycobot280.py)
- [`pymycobot/common.py`](https://github.com/elephantrobotics/pymycobot/blob/44d7fb1c34e1d6c3924ec86617e8f9637f449074/pymycobot/common.py)
- [`pymycobot/mycobot280socket.py`](https://github.com/elephantrobotics/pymycobot/blob/44d7fb1c34e1d6c3924ec86617e8f9637f449074/pymycobot/mycobot280socket.py)
- [`pymycobot/generate.py`](https://github.com/elephantrobotics/pymycobot/blob/44d7fb1c34e1d6c3924ec86617e8f9637f449074/pymycobot/generate.py)
- [`LICENSE`](https://github.com/elephantrobotics/pymycobot/blob/44d7fb1c34e1d6c3924ec86617e8f9637f449074/LICENSE)

- **源码要点：** 以 MyCobot280 串口为例，共用命令层生成帧，串口类发送后等待应答，再解析关节数据。
- **验证边界：** Python 客户端不提供固件闭环实现；串口应答或没有异常不代表工艺动作达标。
