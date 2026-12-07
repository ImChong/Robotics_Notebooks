# Foxglove

> 来源归档（Humanoid Motion Intelligence 开源项目主表）

- **标题：** Foxglove
- **类型：** repo
- **技术路线分组：** 工程与实机部署
- **链接：** https://github.com/foxglove/studio
- **入库日期：** 2026-07-30
- **一句话说明：** 汇集实时话题、MCAP日志、三维场景和自定义面板，用于远程观察机器人状态与复盘异常；统一数据视图有助于把策略输出、传感器时序和安全事件放到同一时间轴上。
- **开源状态（据主表）：** 已开源（以官方仓库 README 为准）
- **策展入口：** [开源项目主表](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E5%BC%80%E6%BA%90%E9%A1%B9%E7%9B%AE%E4%B8%BB%E8%A1%A8.md)
- **沉淀到 wiki：** 是 → [`wiki/entities/foxglove-studio.md`](../../wiki/entities/foxglove-studio.md)
- **核对范围：** 2026-12-07，版本 `a8a589b8`。通读官方 Studio 仓 README 中安装、文档、支持和许可说明，核查默认分支及 v2.9.0 标签的文件清单。
- **通读：** 已完成

## 为什么值得保留

主表将该项列为人形运动智能六条路线之一的工程/研究入口；本库为其建立独立详情节点，便于选型与交叉引用，而不镜像主表全文。

## 对 wiki 的映射

- [Foxglove](../../wiki/entities/foxglove-studio.md)
- [Humanoid Motion Intelligence](../../wiki/entities/humanoid-motion-intelligence.md)

## 2026-12-07 一手资料复核

通读固定版本产品 README 及官方 [本地回放](https://docs.foxglove.dev/docs/visualization/connecting/local-data)、[实时连接](https://docs.foxglove.dev/docs/visualization/connecting/live) 文档。本地同格式分片可合成为单一数据源；若要保留独立数据源则用 Comparison mode。旧 ROS 2 db3 不含消息定义，官方建议先转自包含 MCAP。ROS 设备可走 Bridge；直连 WebSocket 要求客户端可达，而 Remote access 经平台建立连接。未运行桌面程序。
