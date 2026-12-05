# EwokOS 官方仓库

- **官方源码：** https://github.com/MisaZhu/ewokos
- **固定快照：** [68730a71abc9bee9b40caf8165e3ef7801cd9214](https://github.com/MisaZhu/ewokos/tree/68730a71abc9bee9b40caf8165e3ef7801cd9214)。
- **核查日期：** 2026-12-05。
- **许可：** 主仓库根目录 Apache-2.0；第三方库和子模块须分别查阅对应许可。
- **核对范围：** 官方英文及中文 README、架构和目标支持矩阵、QEMU 构建与运行文档、教程第 09–11 章、启动源码、用户态 VFS 与 IPC 入口、项目与板卡子模块声明。
- **通读：** 已完成

## 源码入口与核查

| 范围 | 固定快照中的入口 |
|---|---|
| QEMU 构建、根镜像和设备 | [kernel/Makefile](https://github.com/MisaZhu/ewokos/blob/68730a71abc9bee9b40caf8165e3ef7801cd9214/porting.qemu/kernel/Makefile) 与 [system/Makefile](https://github.com/MisaZhu/ewokos/blob/68730a71abc9bee9b40caf8165e3ef7801cd9214/porting.qemu/system/Makefile) |
| 内核加载用户态与初始化 | [loadinit.c](https://github.com/MisaZhu/ewokos/blob/68730a71abc9bee9b40caf8165e3ef7801cd9214/kernel/loadinit/sd/loadinit.c) 与 [init.c](https://github.com/MisaZhu/ewokos/blob/68730a71abc9bee9b40caf8165e3ef7801cd9214/system/basic/sys/init/init.c) |
| 文件请求调度 | [客户端 vfs.c](https://github.com/MisaZhu/ewokos/blob/68730a71abc9bee9b40caf8165e3ef7801cd9214/system/basic/libc/libewoksys/ewoksys/src/vfs.c)、[IPC syscall 分派](https://github.com/MisaZhu/ewokos/blob/68730a71abc9bee9b40caf8165e3ef7801cd9214/kernel/kernel/src/svc.c) 与 [vfsd.c](https://github.com/MisaZhu/ewokos/blob/68730a71abc9bee9b40caf8165e3ef7801cd9214/system/basic/sys/vfsd/vfsd.c) |

主仓库 `projects` 与 `hardwares` 分别固定于 `e50d19b937d79c9de567734c79df687c907914f2` 与 `bc3350c5763f694bdc2d1e49f228aeae4d94bebc`。板卡与可选加速栈是运行环境选择，不是 QEMU 基础用户态自带能力。

验证：内核命令和 headless 启动命令 dry-run 成功；实际构建在找不到 `aarch64-none-elf-gcc` 时停止（退出 2）。当前环境也没有 `qemu-system-aarch64`；未构建根镜像、启动虚拟机或验证实体板卡。

- **映射：** [EwokOS 详情](../../wiki/entities/project-ewokos.md)。
