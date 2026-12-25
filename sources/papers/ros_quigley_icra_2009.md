# ROS: an open-source Robot Operating System

- **类型：** 论文（ICRA Workshop on Open Source Software，2009）
- **作者：** Morgan Quigley、Brian Gerkey、Ken Conley、Josh Faust、Tully Foote、Jeremy Leibs、Eric Berger、Rob Wheeler、Andrew Ng
- **机构：** Stanford University、Willow Garage、University of Southern California
- **作者原文：** <https://ai.stanford.edu/~ang/papers/icraoss09-ROS.pdf>
- **历史代码：** 论文 §IV-D 记录 SourceForge 当时的 ROS 与 Personal Robots 两库；现存 [ros/ros_comm](https://github.com/ros/ros_comm) 与 [ros/ros_tutorials](https://github.com/ros/ros_tutorials) 是后时代码快照，不能当作 2009 年 commit。
- **核对日期：** 2026-12-25
- **通读：** 已完成
- **核对范围：** Andrew Ng 的 Stanford 作者主页 PDF 下载成功，5 页（标题、§I–V、全部图示、致谢及引用 [1–10]）；Quigley 作者旧路径直连 404 但搜索缓存全文175行与可下载作者副本吻合，Willow Garage 镜像 503。核读官方 noetic-devel 的 `roscpp_tutorials/talker/talker.cpp`（blob f0899ac0dffd16eac09d2961de436b22d14d5468）、ROS1 ros_comm 的公开只读归档状态；未执行 ROS 现成程序。

## 核心内容

1. ROS 旨在让异构主机上的小型计算节点复用独立库，通过 typed messages、topic 发布订阅及同步 service 分离通信与算法。
2. P2P 数据传输避免中心数据服务器反复经慢速无线链路；XML-RPC master 负责名称与连接协商，不承载所有 topic 数据。语言生成器从统一 IDL 构建语言本地类型。
3. 论文示例包含热替换开发节点、记录回放、roslaunch 管理进程图、包依赖、监控和 tf 动态坐标树。图示为设计案例，没有端到端实时性基准。
4. 论文历史上以 BSD 许可发布；现存 Noetic 仓是后续版本（ros_comm 2025-05-31 归档），不是当前 ROS2 工具链。

## 对 wiki 的映射

- [ROS 2009 论文](../../wiki/entities/paper-ros-quigley-2009.md)
