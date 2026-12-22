# SceneFields: Fast Scene Representation for Robotic Manipulation

- **类型：** paper
- **原文：** [arXiv:2612.23382v1 HTML](https://arxiv.org/html/2612.23382v1) · [PDF](https://arxiv.org/pdf/2612.23382v1)
- **作者：** Balakumar Sundaralingam、Adithyavairavan Murali、Stan Birchfield
- **机构：** 英伟达（NVIDIA Learning and Perception Research）
- **核对日期：** 2026-12-22
- **核对范围：** arXiv v1 §I–V、图 1–13 及表 I–V；论文未单列附录；官网和实现另归档。
- **通读：** 已完成

## 摘录与核验

- **接口与方法：** 共享双目网络估计视差并输出物体、机器人掩码；用校准与位姿融合带实例信息的 TSDF，再分别提供抓取点云和规划 ESDF。
- **结果口径：** 同分辨率比较与改用粗 ESDF 的对比要分开。论文给出可见面 94.3%（阈值 5 mm）和 53 次已成功实例的动作时间，不能据此推算真机总体成功率。
- **工程限制：** 相机位姿已知，并非自带 SLAM。相似或遮挡物体可能跨视角关联错，检测可能将大物体拆分；未知场景区域在论文 ESDF 的碰撞判断中按自由区处理，距离均值不能当作安全余量。仓库 Apache-2.0，模型使用 NVIDIA Open Model License，第三方数据各自授权。

## 关联材料

- [独立详情](../../wiki/entities/paper-scenefields.md)
- [源码归档](../../sources/repos/scenefields.md)
- [官网归档](../../sources/sites/scenefields-project.md)
