# SLAM-All-In-One：中文 SLAM 学习与代码资料汇编

- **原始仓库：** [zhouyong1234/SLAM-All-In-One](https://github.com/zhouyong1234/SLAM-All-In-One)
- **核对版本：** [4c1ff46](https://github.com/zhouyong1234/SLAM-All-In-One/tree/4c1ff46044f37f86c6b930bb5f943e247e82906a)
- **核对范围：** 根 README、未截断的完整目录树、IMU 预积分文档说明、MSCKF 子包 README/清单与 fast_gicp 配准示例；未逐一阅读每份转载文献、未构建或回放各子包。
- **通读：** 已完成
- **许可边界：** 根没有 LICENSE；部分子目录有各自 LICENSE，不能推断汇编整体获准再分发。只做链接导航，不镜像文件。

| 目录 | 所含资源 | 使用边界 |
| --- | --- | --- |
| `NOTE笔记`、`SLAM代码公式推导`、`SLAM综述文章` | 中文笔记、预积分与误差传播文档、综述阅读入口 | 公式应对照上游论文，区分四元数顺序和左右扰动 |
| `MSCKF系列代码`、`VIO系列` | MSCKF-VIO-noted 的 ROS 子包、其他 VIO/VO 实现快照 | 用子包文档核依赖，不能按仓库根目录统一构建 |
| `SLAM多传感器融合定位` 与 `SLAM多传感器融合建图` | FAST_LIO_LOCALIZATION、LVI-SAM 等多种快照 | 已知地图定位与在线建图不同，不能用单一入口或指标代表 |
| `SLAM常用工具包`、`SLAM框架搭建`、`开源SLAM框架注释` | fast_gicp、OpticalSLAM、FAST-LIO 等镜像或注释代码 | 不把这里的快照当上游最新版 |

静态核对了 [fast_gicp 示例源码](https://github.com/zhouyong1234/SLAM-All-In-One/blob/4c1ff46044f37f86c6b930bb5f943e247e82906a/SLAM%E5%B8%B8%E7%94%A8%E5%B7%A5%E5%85%B7%E5%8C%85/fast_gicp/src/align.cpp)：读取两份 PCD、去除近零点与体素降采样、比较若干配准算法并输出单次/重复计时与适应度。它没有回环或地图管理，不是完整 SLAM。
