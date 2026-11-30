# Kimera-Multi：分布式多机器人度量语义 SLAM / Robust, Distributed, Dense Metric-Semantic SLAM for Multi-Robot Systems

- **作者：** Yulun Tian、Yun Chang、Fernando Herrera Arias、Carlos Nieto-Granda、Jonathan P. How、Luca Carlone
- **出版：** IEEE Transactions on Robotics, 2022；[DOI](https://doi.org/10.1109/TRO.2021.3137751)
- **原文：** [arXiv](https://arxiv.org/abs/2106.14386) · [PDF](https://arxiv.org/pdf/2106.14386)
- **官方资料：** [MIT SPARK 项目页](https://web.mit.edu/sparklab/2023/08/25/Kimera-Multi__Robust_Distributed_Dense_Metric-Semantic_SLAM_for_Multi-Robot-Systems.html) · [Campus 数据](https://github.com/MIT-SPARK/Kimera-Multi-Data) · [MIT-SPARK/Kimera-Multi](https://github.com/MIT-SPARK/Kimera-Multi/tree/814bfe279b5e7b86be2650af49f122502b84b738)
- **核对范围：** 论文全文：系统架构、分布式前端与 D-GNC、网格优化、仿真/数据集/真实采集实验及局限。
- **通读：** 已完成

表 I 的有真值 Medfield 仿真序列，D-GNC ATE 3.92 m，集中 GNC 3.88 m，PCM 12.5 m（2396 m 是全队总长度）。表 II 的 Vicon Room 2，协作传输 24.4 MB，对照集中上传全部关键点 83.9 MB；该节省不适用于所有数据。表 III 的模拟 Camp 合并语义网格标签精度 79.4%→95.2%，City 则为 76.1%→78.8%。实地 Medfield/Stata 无完整轨迹真值，论文另报起终点误差，不应与仿真 ATE 混用。

官方仓库主要组织 ROS 启动、依赖清单和配置；时序图基于 Jackal 启动文件、示例及 README 的模块接线，不等于实测。仓库清单引用独立的 Kimera-Distributed、Kimera-Multi-LCD、DPGO 与 Kimera-PGMO。根目录未见 LICENSE，package.xml 标注 BSD；各子仓许可分开核对。示例单 ROS master 不等于论文的间歇联网部署。

- **Wiki：** [项目节点](../../wiki/entities/paper-kimera-multi.md)
