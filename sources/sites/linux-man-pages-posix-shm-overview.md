# Linux man-pages: POSIX shared memory overview

> 来源归档（ingest）

- **来源：** <https://man7.org/linux/man-pages/man7/shm_overview.7.html>
- **入库日期：** 2026-12-12
- **通读：** 已完成
- **核对范围：** 通读 Linux man-pages 6.19 的 shm_overview(7) 手册页，DESCRIPTION、NOTES、SEE ALSO 到版本及持久性说明；不代表通读所有 IPC 接口手册。

## 核对笔记

- 初始化路径是创建对象、调整尺寸、映射进每个进程。共享的是对象背后的内存，不保证两进程的虚拟地址一样。
- 关闭文件描述符、解除映射和移除可打开的名字是三件不同的事。unlink 与最后一个映射释放共同决定对象生命周期。
- 共享内存只解决访问同一份数据，不定义生产者发布顺序，也不自带同步和跨进程对象布局兼容。

## 对 wiki 的映射

- [ipc-inter-process-communication](../../wiki/concepts/ipc-inter-process-communication.md)
