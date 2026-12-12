# roh_demos

> 来源归档（国内具身开源全景）

- **标题：** roh_demos
- **类型：** repo
- **机构：** 傲意科技
- **链接：** https://github.com/oymotion/roh_demos
- **分类：** 工程与工具
- **入库日期：** 2026-09-06
- **一句话说明：** 傲意科技 开源项目 roh_demos（工程与工具），见 [国内具身开源全景](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)。
- **沉淀到 wiki：** [`wiki/entities/cn-os-roh-demos.md`](../../wiki/entities/cn-os-roh-demos.md)

## 开源状态

- **许可：** 未见固定快照根目录独立许可证，不由示例公开推断再分发授权。

## 对 wiki 的映射

- [wiki/entities/cn-os-roh-demos.md](../../wiki/entities/cn-os-roh-demos.md)

## 一手资料核对

- **固定源码：** [`ca7d67fe`](https://github.com/oymotion/roh_demos/tree/ca7d67fe30cd3d9ec002f973c10cea461d02e326)
- **核对范围：** 读取下列固定版本的公开资料；通读状态限本文所述文档与接口，不覆盖固件、SDK 二进制内部或整机联调。未运行上游项目。
- **通读：** 已完成

- [README.md](https://github.com/oymotion/roh_demos/blob/ca7d67fe30cd3d9ec002f973c10cea461d02e326/README.md)
- [loop_test/README.md](https://github.com/oymotion/roh_demos/blob/ca7d67fe30cd3d9ec002f973c10cea461d02e326/loop_test/README.md)
- [loop_test/loop_test.py](https://github.com/oymotion/roh_demos/blob/ca7d67fe30cd3d9ec002f973c10cea461d02e326/loop_test/loop_test.py)

**实现证据：** 根 README 指向分类演示；loop_test 的 Application 用 Modbus 读写例程，并按有载和无载执行不同循环，而不是一份反馈精度测量报告。

**许可：** 未见固定快照根目录独立许可证，不由示例公开推断再分发授权。

**复现边界：** 循环程序不是耐久寿命结果，不保证所列演示都适用于任一协议或手型。
