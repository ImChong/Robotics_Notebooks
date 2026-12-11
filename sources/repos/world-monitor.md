# World Monitor 官方资料与公开地震图层源码

- **类型：** 官方仓库、技术文档和源码
- **维护者：** koala73
- **项目：** https://www.worldmonitor.app/
- **代码：** https://github.com/koala73/worldmonitor
- **源码快照：** `1d5de2e6fd86bef21cf30e2b68596e7b6006afa5`
- **核对范围：** 固定提交的许可证说明与公共地震数据客户端、RPC 通读，README 的项目接口与开源范围、采集与地图加载分支静态核对；并非整仓审核。未执行或部署项目。
- **通读：** 已完成

## 一手入口

- [官方 README](https://github.com/koala73/worldmonitor/blob/1d5de2e6fd86bef21cf30e2b68596e7b6006afa5/README.md) · [许可说明](https://github.com/koala73/worldmonitor/blob/1d5de2e6fd86bef21cf30e2b68596e7b6006afa5/docs/license.mdx)
- [公开地震采集任务](https://github.com/koala73/worldmonitor/blob/1d5de2e6fd86bef21cf30e2b68596e7b6006afa5/scripts/seed-earthquakes.mjs) · [快照读取 RPC](https://github.com/koala73/worldmonitor/blob/1d5de2e6fd86bef21cf30e2b68596e7b6006afa5/server/worldmonitor/seismology/v1/list-earthquakes.ts)
- [地震前端客户端](https://github.com/koala73/worldmonitor/blob/1d5de2e6fd86bef21cf30e2b68596e7b6006afa5/src/services/earthquakes.ts) · [前端加载器](https://github.com/koala73/worldmonitor/blob/1d5de2e6fd86bef21cf30e2b68596e7b6006afa5/src/app/data-loader.ts)

## 核对摘记

- 采集脚本归并公开来源后独立写入快照；RPC 读取快照并返回列表。
- 浏览器端优先使用非空预加载数据；其余经带超时的缓存与回退逻辑处理，然后更新地震地图图层。
- 许可证区分平台源码、部分薄客户端和托管服务；开源不表示数据授权自动继承。
- [对应独立详情](../../wiki/entities/world-monitor.md)
