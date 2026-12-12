# hobot_stereonet

- **官方源码：** [D-Robotics/hobot_stereonet 固定提交 9490cd7](https://github.com/D-Robotics/hobot_stereonet/tree/9490cd7f38abf4604ffc403bf1799da3a7c2cad2)（Apache-2.0）。
- **通读：** 已完成
- **核对范围：** README、LICENSE、CMake、两个通用 launch、组件内订阅/标定/队列/推理/发布入口、处理对象 init/forward_sync/forward_async/postprocess 和视差投影分支；不推断私有训练链或外部相机驱动实现。
- **关键边界：** 双线程默认分支用同步 BPU 调用，单线程在线分支预处理、推理和后处理分离；发布时丢逆序时间戳。代码将大于 1 s 的延迟样本记为 0，不应直接把日志当独立端到端时延报告。未运行硬件。

> 来源归档（国内具身开源全景）

- **标题：** hobot_stereonet
- **类型：** repo
- **机构：** 地瓜机器人
- **链接：** https://github.com/D-Robotics/hobot_stereonet
- **分类：** 工程与工具
- **入库日期：** 2026-09-06
- **一句话说明：** 地瓜机器人 开源项目 hobot_stereonet（工程与工具），见 [国内具身开源全景](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)。
- **沉淀到 wiki：** [`wiki/entities/cn-os-hobot-stereonet.md`](../../wiki/entities/cn-os-hobot-stereonet.md)

## 开源状态

- **已开源**：公开仓库（以 README 与 release 为准）。

## 对 wiki 的映射

- [wiki/entities/cn-os-hobot-stereonet.md](../../wiki/entities/cn-os-hobot-stereonet.md)
