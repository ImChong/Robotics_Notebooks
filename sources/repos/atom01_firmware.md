# atom01_firmware

> 来源归档

- **标题：** atom01_firmware
- **类型：** repo
- **来源：** Roboparty（GitHub 组织）
- **链接：** https://github.com/Roboparty/atom01_firmware
- **入库日期：** 2026-04-25
- **一句话说明：** Atom01 的固件与板端运行仓库，覆盖通信（如 USB2CAN）、板级构建与运行守护等底层执行能力。
- **沉淀到 wiki：** 否（待补齐通信与控制链条对照后再沉淀）

---

- **核对范围：** 2026-12-07，根仓 readme.md、.gitmodules 和根仓锁定的 USB 转 CAN 子模块启动实现。
- **通读：** 已完成

## 为什么值得保留

- 直接关联真实机器人控制闭环中的实时与通信稳定性
- 是上层策略在板端可执行性的关键依赖
- 可与部署仓库共同构成“控制软件栈最底层”参考样例

## 与本仓库现有资料的关系

- [roboto_origin.md](roboto_origin.md) 的固件子模块
- 与 `sources/notes/sim2real.md` 的落地环节相关

## 本批核对

公开入口区分 CAN 适配固件与两个 Linux 镜像构建子模块；适配器注册 FDCAN 通道后启用 USB。

- [Roboparty/atom01_firmware，提交 f06f409f](https://github.com/Roboparty/atom01_firmware/tree/f06f409f0c627afa05ea42f8cbf0f8ce017621a1)
- [readme.md](https://github.com/Roboparty/atom01_firmware/blob/f06f409f0c627afa05ea42f8cbf0f8ce017621a1/readme.md)
