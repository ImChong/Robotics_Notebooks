# wuji-description

> 来源归档（国内具身开源全景）

- **标题：** wuji-description
- **类型：** repo
- **机构：** 舞肌科技
- **链接：** https://github.com/wuji-technology/wuji-description
- **分类：** 本体模型资产
- **入库日期：** 2026-09-06
- **一句话说明：** 舞肌科技 开源项目 wuji-description（本体模型资产），见 [国内具身开源全景](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)。
- **沉淀到 wiki：** [`wiki/entities/cn-os-wuji-description.md`](../../wiki/entities/cn-os-wuji-description.md)

## 开源状态

- **许可：** 根目录 MIT；外部依赖与未随仓分发的材料不因模型许可自动取得授权。

## 对 wiki 的映射

- [wiki/entities/cn-os-wuji-description.md](../../wiki/entities/cn-os-wuji-description.md)

## 一手资料核对

- **固定源码：** [`9d718e1f`](https://github.com/wuji-technology/wuji-description/tree/9d718e1f9cec3f2916094d2a53d4abc2240505d9)
- **核对范围：** 读取下列固定版本的公开资料；通读状态限本文所述文档与接口，不覆盖固件、SDK 二进制内部或整机联调。未运行上游项目。
- **通读：** 已完成

- [README.md](https://github.com/wuji-technology/wuji-description/blob/9d718e1f9cec3f2916094d2a53d4abc2240505d9/README.md)
- [hand/body/launch/display.launch.py](https://github.com/wuji-technology/wuji-description/blob/9d718e1f9cec3f2916094d2a53d4abc2240505d9/hand/body/launch/display.launch.py)
- [hand/body/package.xml](https://github.com/wuji-technology/wuji-description/blob/9d718e1f9cec3f2916094d2a53d4abc2240505d9/hand/body/package.xml)
- [LICENSE](https://github.com/wuji-technology/wuji-description/blob/9d718e1f9cec3f2916094d2a53d4abc2240505d9/LICENSE)

**实现证据：** ROS 显示入口读取指定手侧的 ROS URDF，启用 robot_state_publisher、joint_state_publisher_gui 与 RViz；其它格式的加载路径见当前 README。

**许可：** 根目录 MIT；外部依赖与未随仓分发的材料不因模型许可自动取得授权。

**复现边界：** 此处检查的是模型资产与 ROS 显示入口，没有运行仿真或校验实体关节精度。
