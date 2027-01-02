# 智元灵渠 OS · 官方说明与 1.0 发布公告

- **机构：** 智元机器人（AGIBOT）、开放原子国际开源基金会
- **链接：** <https://www.agibot.com.cn/support/manuals/p22>
- **通读：** 已完成
- **核对范围：** 智元 Alpha 手册全文及其链接的公开技术文档（见代码归档）；智元 2026 创新日公告的灵渠 OS 发布与开源段落、基金会的项目捐赠和社区进展说明。公告是发布范围的证据，不是 1.0 源码。
- **核对日期：** 2026-12-21；2027-01-02 补查官方社区版文档

- [Alpha 官方手册](https://www.agibot.com.cn/support/manuals/p22)：以远征 A2 为基线，接入 AimRT，列跨平台软件框架、双足 PPO、MuJoCo/Isaac Gym 和部署入口。
- [Link-U OS 产品站](https://link-u-os.agibot.com/)：说明产品的全栈分层与兼容范围，不能据此断定全栈源码已经可获取。
- [智元创新日公告](https://www.agibot.com.cn/news/company/post-261)：宣布 1.0 及计划于 2026 年底全面开源。
- [开放原子基金会公告](https://www.openatom.org/journalism/detail/VGNzmsoDqUef)及[社区工作进展](https://openatom.org/journalism/detail/tVF7VKiMTJr5)：宣布捐赠并推进孵化和社区共建。
- [主仓 Releases](https://github.com/Link-U-OS/Link-U-OS/releases)核对时没有条目；结合主仓 README 和官网公告，2026-12-21 当时未定位到公开的 1.0 全栈源码入口。Releases 为空本身不代表仓库未开源。

关联：[技术文档与源码归档](../repos/agibot-link-u-os.md) · [知识详情](../../wiki/entities/agibot-link-u-os.md)

## 2027-01-02 更新：1.0 社区文档与实际源码核对

- [官网](https://link-u-os.agibot.com/)与[快速上手](https://link-u-os.agibot.com/docs/01-getting-started/quickstart.html)：指向 AtomGit 匿名 HTTPS 工作区同步，Ubuntu 24.04 x86_64、100 GB 以上磁盘，源码构建 QEMU ARM64 最小镜像而非直接提供预构建映像。
- [版本固定指南](https://link-u-os.agibot.com/docs/02-core-capabilities/build-system/manifest-revision.html)描述通过清单锁定每个子仓提交以保证可复现。实查清单 2026-12-30 的 main 改为使用分支名，不等同于文档说的固定 SHA。
- [A3 双域案例](https://link-u-os.agibot.com/docs/03-boards-and-cases/a3-robot.html)：厂商文档介绍 RK3588S/RK3588 双计算域和 Yocto Scarthgap、Linux 6.6.162 PREEMPT_RT、AimRT/ROS 2 Jazzy 与 HAL，未独立验证视频或真机运行数据，不能与 Alpha A2 样例混用。
- 通读本次三篇文档正文，并实际检查 AtomGit 的 54 个清单项目 main 引用和 5 仓浅克隆；详见[源码归档](../repos/agibot-link-u-os.md)。未核实所有发布承诺涉及的组件，未构建或部署。
