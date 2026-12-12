# Linux OS basics for the controller hot path

- **发布方：** Linux man-pages 项目及 Linux kernel 文档。
- **通读：** 已完成
- **核对范围：** 本档对应概念页所用章节，不是整个操作系统手册或内核源码。核对 [fork(2) DESCRIPTION](https://man7.org/linux/man-pages/man2/fork.2.html#DESCRIPTION) 的地址空间和文件描述符段落，[pthreads(7) DESCRIPTION](https://man7.org/linux/man-pages/man7/pthreads.7.html#DESCRIPTION) 的共享与每线程属性段落，[sched(7) DESCRIPTION](https://man7.org/linux/man-pages/man7/sched.7.html#DESCRIPTION) 的 Scheduling policies 及 SCHED_FIFO 小节，[mlock(2) DESCRIPTION](https://man7.org/linux/man-pages/man2/mlock.2.html#DESCRIPTION) 的页驻留和按需锁定，[fsync(2) DESCRIPTION](https://man7.org/linux/man-pages/man2/fsync.2.html#DESCRIPTION) 的持久化边界，以及 [Linux kernel EEVDF Scheduler](https://www.kernel.org/doc/html/latest/scheduler/sched-eevdf.html)。
- **边界：** Linux kernel 文档说 6.6 开始向 EEVDF 迁移；不由文档版本直接推断读者当前内核采用何种调度实现。正文的机器人主控分进程、控制线程与日志隔离是工程示例，不是上游承诺的部署配置或时延。
