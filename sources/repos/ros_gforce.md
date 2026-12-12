# ros_gforce

> 来源归档（国内具身开源全景）

- **标题：** ros_gforce
- **类型：** repo
- **机构：** 傲意科技
- **链接：** https://github.com/oymotion/ros_gforce
- **分类：** SDK/驱动
- **入库日期：** 2026-09-06
- **一句话说明：** 傲意科技 开源项目 ros_gforce（SDK/驱动），见 [国内具身开源全景](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)。
- **沉淀到 wiki：** [`wiki/entities/cn-os-ros-gforce.md`](../../wiki/entities/cn-os-ros-gforce.md)

## 开源状态

- **许可：** 未见固定快照根目录独立许可证，`package.xml` 的 license 值为 TODO。

## 对 wiki 的映射

- [wiki/entities/cn-os-ros-gforce.md](../../wiki/entities/cn-os-ros-gforce.md)

## 一手资料核对

- **固定源码：** [`1b91a0f4`](https://github.com/oymotion/ros_gforce/tree/1b91a0f4230144846ca1fc95ce5336c2823c2d00)
- **核对范围：** 读取下列固定版本的公开资料；通读状态限本文所述文档与接口，不覆盖固件、SDK 二进制内部或整机联调。未运行上游项目。
- **通读：** 已完成

- [README.md](https://github.com/oymotion/ros_gforce/blob/1b91a0f4230144846ca1fc95ce5336c2823c2d00/README.md)
- [package.xml](https://github.com/oymotion/ros_gforce/blob/1b91a0f4230144846ca1fc95ce5336c2823c2d00/package.xml)
- [src/gforce_pub.py](https://github.com/oymotion/ros_gforce/blob/1b91a0f4230144846ca1fc95ce5336c2823c2d00/src/gforce_pub.py)

**实现证据：** 发布器 `src/gforce_pub.py` 按收到的数据类型发布肌电以及四元数、加速度、角速度等；依赖 README 指定的 bluepy，并非新的 Bleak 包。

**许可：** 未见固定快照根目录独立许可证，`package.xml` 的 license 值为 TODO。

**复现边界：** 没有 ROS 2 或现代系统兼容性的静态保证；没有查到该包替上层手势分类或指令控制背书。
