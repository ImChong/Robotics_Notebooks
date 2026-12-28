# HyViGS-SLAM: Hybrid Gaussian Splatting SLAM with Classical Visual-Inertial Estimation and Geometric Foundation Model

- **论文：** [arXiv:2612.41122v1](https://arxiv.org/abs/2612.41122v1) · [PDF](https://arxiv.org/pdf/2612.41122v1) · [HTML](https://arxiv.org/html/2612.41122v1)
- **作者：** Junxiang Pang、Lipu Zhou，北京航空航天大学，2026-12-24。
- **项目：** [官方项目页](https://geneta2580.github.io/HyViGS-SLAM.io/)
- **核对范围：** v1 PDF 9 页，正文 I–V、图 1–5、表 I–V 和参考文献，项目页公开正文、方法图与实验表说明。未见额外附录。
- **通读：** 已完成
- **证据边界：** 论文报告的真实数据集回放，不是实机在线导航闭环；未复跑代码，官网 Github 按钮无 URL。

## 核心摘记

1. 第 III-A/B：PyVINS 用 GTSAM 滑窗融合稀疏 bearing 观测和预积分残差，独立输出米制相机位姿。
2. 第 III-C：DA3 在无重叠关键帧批次预测深度和置信，Umeyama 将预测相机中心与 VIO 对齐，仅取尺度恢复米制深度；使用 VIO 位姿反投影。
3. 第 III-D/E：整批关键帧先插入再联合优化；Gaussian 密度控制阈值按批次进度而非迭代数触发。SALAD 检索/PnP 验证与异步 PGO 更新相机位姿及相应 Gaussians。
4. 表 I/II：15 个真实数据序列均完成；ORI、Oxford Spires、Hilti 2026 的均值 ATE 为 0.163、0.611、0.556 m。渲染误差与定位失败需独立报告。
5. 表 IV/V：10 帧批次、48GB RTX PRO 5000；R03 跟踪 88.57ms/frame，GFM 654.93ms/batch，建图 11.40s/batch；R03–R05 平均系统 10.32 FPS、8.91 GiB，地图 13.91 MB。

- **对 wiki 的映射：** [HyViGS-SLAM](../../wiki/entities/paper-hyvigs-slam.md)
