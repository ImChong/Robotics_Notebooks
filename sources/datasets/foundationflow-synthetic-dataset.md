# FoundationFlow Synthetic Dataset（FFSD）

- **官方数据卡：** <https://huggingface.co/datasets/nvidia/FoundationFlow-Synthetic-Dataset>
- **版本：** 1.0（2026-11 创建，2026-12-24 浏览器核对）
- **许可与访问：** 卡片标 CC BY 4.0，源资产保留各自归属与许可；文件需要登录并接受信息共享条件。显示总文件规模 3.35 TB，未下载或验哈希。
- **核对范围：** 通读公开数据卡全部正文、episode 布局、切分、标注字段、伦理说明；未读取受门控文件。
- **通读：** 已完成

| 子集 | train | val | extra | 合计 |
|---|---:|---:|---:|---:|
| Droid（合成 RoboLab Franka，非真实 DROID） | 80 | 20 | 0 | 100 |
| Agibot | 50 | 6 | 100 | 156 |
| Galbot | 135 | 15 | 0 | 150 |
| Synth_Human | 600 | 30 | 0 | 630 |

合计 1,036 episodes；额外 Agibot 100 条没有用于论文训练/评价。数据卡记录每条 episode.json、RGB 视频、annotations.hdf5、内参/轨迹/来源元数据；机器人另有 geometry.hdf5。人类 `stored_adjacent` 标注存 source/destination 桢号、flow_xy_px、matched_depth_m、rejection_flags，拒绝项 NaN。机器人 `rigid_reconstruction` 需根据像素 track IDs、刚体位姿、相机轨迹和源深度重建指定帧间对应，不能误读机器人 annotations 中空的 motion 数据集为零流。机器人左目有深度标签，右目 RGB-only；全数据使用光轴深度 Z（米），光学坐标 +X 右、+Y 下、+Z 前，geometry-sidecar pose 为 camera-to-world，四元数 wxyz。若要求世界系独立运动，应分别变换两个端点再相减。

Droid 1280×720 15 fps，轮式双臂人形 640×360 10/20 fps，人体 1280×720 30 fps；记录帧率并非策略或模型频率。论文 B 中配对的时间间隔、划分与所用样本数和这里发布的完整 episode 总数不同。不同组件的任务成功筛选也不同（论文 B：Franka 含失败尝试，Galbot/AgiBot 训练集合保成功轨迹），并非全部真实操作任务都成功。

[论文归档](../papers/foundationflow_arxiv_2612_02196.md) · [源码归档](../repos/foundationflow.md) · [站内实体](../../wiki/entities/paper-foundationflow.md)
