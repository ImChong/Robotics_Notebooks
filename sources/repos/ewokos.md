# EwokOS 官方仓库

- **官方源码：** https://github.com/MisaZhu/ewokos
- **固定快照：** [68730a71abc9bee9b40caf8165e3ef7801cd9214](https://github.com/MisaZhu/ewokos/tree/68730a71abc9bee9b40caf8165e3ef7801cd9214)。
- **核查日期：** 2026-12-05。
- **许可：** 主仓库根目录 Apache-2.0；第三方库和子模块须分别查阅对应许可。
- **核对范围：** 官方英文及中文 README、架构和目标支持矩阵、QEMU 构建与运行文档、教程第 09–11 章、启动源码、用户态 VFS 与 IPC 入口、项目与板卡子模块声明。
- **通读：** 已完成

## 2027-01-01 增量核查

- 固定快照：[d6eb1972a93a30e1ed56cab7f4f2d7e631404c26](https://github.com/MisaZhu/ewokos/tree/d6eb1972a93a30e1ed56cab7f4f2d7e631404c26)。上次核查的 QEMU 启动链保留下方历史快照。
- 本次检查官方英文 README、新旧中文标题与关键段落、IPC/Capability/RCU/SGLang/KUDA Graph 教程相关段落、原始 kudacc 20 页 PDF 正文及附录文字（详见[论文归档](../papers/kudacc-ewokos-technical-paper.md)）、Orin Nano 和 Apple M4 新评测记录。未逐行通读所有板卡手册或所有源码文件，下面链接定位已核对的关键证据和后续复现入口。
- 子模块 Gitlink（未拉取全部子模块）：[projects](https://github.com/MisaZhu/ewokos.projects/tree/f3be0da150606eb400e0b6c189f9aec608e08131)、[hardwares](https://github.com/MisaZhu/ewokos.hardwares/tree/8f5b6f99e08285aea9f23f8f159c097bef445831)、[devtools](https://github.com/misazhu/ewokos.dev/tree/c51d21bce4e8bed2971a52f9a6890b2de59e19c0)。主仓库 Apache-2.0，其他组件许可分别核对，论文称 kudacc MIT。

| 更新 / 范围 | 一手入口 |
|---|---|
| IPC 字段、寄存器路径、折叠缓冲及异常回退 | [09 IPC](https://github.com/MisaZhu/ewokos/blob/d6eb1972a93a30e1ed56cab7f4f2d7e631404c26/docs/wiki/09-ipc.md)，[kernel ipc.c](https://github.com/MisaZhu/ewokos/blob/d6eb1972a93a30e1ed56cab7f4f2d7e631404c26/kernel/kernel/src/ipc.c)，[libc ipc.c](https://github.com/MisaZhu/ewokos/blob/d6eb1972a93a30e1ed56cab7f4f2d7e631404c26/system/basic/libc/libewoksys/ewoksys/src/ipc.c)，[ipc_fast.c](https://github.com/MisaZhu/ewokos/blob/d6eb1972a93a30e1ed56cab7f4f2d7e631404c26/system/basic/libc/libewoksys/ewoksys/src/ipc_fast.c) |
| 基准设计 | [ipcbench.c](https://github.com/MisaZhu/ewokos/blob/d6eb1972a93a30e1ed56cab7f4f2d7e631404c26/system/basic/bin/ipcbench/ipcbench.c)，[ipcecho.c](https://github.com/MisaZhu/ewokos/blob/d6eb1972a93a30e1ed56cab7f4f2d7e631404c26/system/basic/sbin/ipcecho/ipcecho.c) |
| 共享内存授权 | [21 Capability](https://github.com/MisaZhu/ewokos/blob/d6eb1972a93a30e1ed56cab7f4f2d7e631404c26/docs/wiki/21-capability.md)，[shm.c](https://github.com/MisaZhu/ewokos/blob/d6eb1972a93a30e1ed56cab7f4f2d7e631404c26/kernel/kernel/src/mm/shm.c) |
| 性能核优先和内核尾时延 | [proc.c](https://github.com/MisaZhu/ewokos/blob/d6eb1972a93a30e1ed56cab7f4f2d7e631404c26/kernel/kernel/src/proc.c) 的 `core_fetch_scan/core_fetch`，[RCU-lite §33.10](https://github.com/MisaZhu/ewokos/blob/d6eb1972a93a30e1ed56cab7f4f2d7e631404c26/docs/wiki/33-rcu.md) |
| 计算/服务接口 | [28 KUDA](https://github.com/MisaZhu/ewokos/blob/d6eb1972a93a30e1ed56cab7f4f2d7e631404c26/docs/wiki/28-kuda.md)，[31 kudacc](https://github.com/MisaZhu/ewokos/blob/d6eb1972a93a30e1ed56cab7f4f2d7e631404c26/docs/wiki/31-kudacc.md)，[32 KUDA Graph](https://github.com/MisaZhu/ewokos/blob/d6eb1972a93a30e1ed56cab7f4f2d7e631404c26/docs/wiki/32-kuda-graph.md)，[34 SGLang](https://github.com/MisaZhu/ewokos/blob/d6eb1972a93a30e1ed56cab7f4f2d7e631404c26/docs/wiki/34-sglang.md) |
| 板端性能 | [Orin Nano §8.128–8.130 及后续 final3](https://github.com/MisaZhu/ewokos/blob/d6eb1972a93a30e1ed56cab7f4f2d7e631404c26/docs/benchmark/orin-nano-step-by-step.md#orin-kudacc-three-final)，[M4 §5.2](https://github.com/MisaZhu/ewokos/blob/d6eb1972a93a30e1ed56cab7f4f2d7e631404c26/docs/benchmark/apple-m4-kuda-step-by-step.md) |

**复核结果：** QEMU 内核 `make -n` 退出 0，`make -n run-headless HOME=/tmp/ewok-empty-share QEMU_HOSTFWD= QEMU_SNAPSHOT=yes` 退出 0，展开 AArch64 SMP 4、16KiB page、`-snapshot`、空共享目录且未转发端口；`make` 退出 2（`aarch64-none-elf-gcc: command not found`），本机没有 `qemu-system-aarch64`。仅配方检查，未启动虚拟机、运行 ipcbench/算子或下载权重。源码契约关于 BKL 与吞吐数字，以作者报告而非第三方测试标记。

## 源码入口与核查（2026-12-05 历史快照）

| 范围 | 固定快照中的入口 |
|---|---|
| QEMU 构建、根镜像和设备 | [kernel/Makefile](https://github.com/MisaZhu/ewokos/blob/68730a71abc9bee9b40caf8165e3ef7801cd9214/porting.qemu/kernel/Makefile) 与 [system/Makefile](https://github.com/MisaZhu/ewokos/blob/68730a71abc9bee9b40caf8165e3ef7801cd9214/porting.qemu/system/Makefile) |
| 内核加载用户态与初始化 | [loadinit.c](https://github.com/MisaZhu/ewokos/blob/68730a71abc9bee9b40caf8165e3ef7801cd9214/kernel/loadinit/sd/loadinit.c) 与 [init.c](https://github.com/MisaZhu/ewokos/blob/68730a71abc9bee9b40caf8165e3ef7801cd9214/system/basic/sys/init/init.c) |
| 文件请求调度 | [客户端 vfs.c](https://github.com/MisaZhu/ewokos/blob/68730a71abc9bee9b40caf8165e3ef7801cd9214/system/basic/libc/libewoksys/ewoksys/src/vfs.c)、[IPC syscall 分派](https://github.com/MisaZhu/ewokos/blob/68730a71abc9bee9b40caf8165e3ef7801cd9214/kernel/kernel/src/svc.c) 与 [vfsd.c](https://github.com/MisaZhu/ewokos/blob/68730a71abc9bee9b40caf8165e3ef7801cd9214/system/basic/sys/vfsd/vfsd.c) |

主仓库 `projects` 与 `hardwares` 分别固定于 `e50d19b937d79c9de567734c79df687c907914f2` 与 `bc3350c5763f694bdc2d1e49f228aeae4d94bebc`。板卡与可选加速栈是运行环境选择，不是 QEMU 基础用户态自带能力。

验证：内核命令和 headless 启动命令 dry-run 成功；实际构建在找不到 `aarch64-none-elf-gcc` 时停止（退出 2）。当前环境也没有 `qemu-system-aarch64`；未构建根镜像、启动虚拟机或验证实体板卡。

- **映射：** [EwokOS 详情](../../wiki/entities/project-ewokos.md)。
