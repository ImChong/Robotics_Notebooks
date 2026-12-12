# fairino-python-sdk

> 来源归档（国内具身开源全景）

- **标题：** fairino-python-sdk
- **类型：** repo
- **机构：** 法奥意威
- **链接：** https://github.com/FAIR-INNOVATION/fairino-python-sdk
- **分类：** SDK/驱动
- **入库日期：** 2026-09-06
- **一句话说明：** 法奥意威 开源项目 fairino-python-sdk（SDK/驱动），见 [国内具身开源全景](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)。
- **沉淀到 wiki：** [`wiki/entities/cn-os-fairino-python-sdk.md`](../../wiki/entities/cn-os-fairino-python-sdk.md)

## 开源状态

- **固定提交的许可范围：** 根目录 Apache-2.0；控制器固件不在该公告范围。

## 对 wiki 的映射

- [wiki/entities/cn-os-fairino-python-sdk.md](../../wiki/entities/cn-os-fairino-python-sdk.md)

## 一手资料核对

- **固定快照：** [`89204483`](https://github.com/FAIR-INNOVATION/fairino-python-sdk/tree/89204483fb250a06094151c45fe2476f7a02ee04)。
- **核对范围：** 仓库 README 及下列已核对文件，范围限本文所述入口、公开调用链和许可；较大实现文件仅核对相关接口和分支。未执行源码或连接硬件。
- **通读：** 已完成
- [`README.md`](https://github.com/FAIR-INNOVATION/fairino-python-sdk/blob/89204483fb250a06094151c45fe2476f7a02ee04/README.md)
- [`linux/fairino/README.txt`](https://github.com/FAIR-INNOVATION/fairino-python-sdk/blob/89204483fb250a06094151c45fe2476f7a02ee04/linux/fairino/README.txt)
- [`linux/fairino/Robot.py`](https://github.com/FAIR-INNOVATION/fairino-python-sdk/blob/89204483fb250a06094151c45fe2476f7a02ee04/linux/fairino/Robot.py)
- [`linux/example/TestBasicCommand.py`](https://github.com/FAIR-INNOVATION/fairino-python-sdk/blob/89204483fb250a06094151c45fe2476f7a02ee04/linux/example/TestBasicCommand.py)
- [`LICENSE`](https://github.com/FAIR-INNOVATION/fairino-python-sdk/blob/89204483fb250a06094151c45fe2476f7a02ee04/LICENSE)

- **源码要点：** Linux RPC 初始化连接 CNDE 状态通道，再验证服务器并启动相关接收；关节动作请求之前读取客户端可见的安全状态。
- **验证边界：** 客户端安全状态检查不能代替实机安全验证；控制器固件、Windows 和 TLS/UDP 支路不在本次通读范围。
