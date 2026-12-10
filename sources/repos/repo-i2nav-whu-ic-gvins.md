# i2Nav-WHU/IC-GVINS：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/i2Nav-WHU/IC-GVINS
- **入库日期：** 2026-12-10
- **核对范围：** 固定提交下的 `README.md`、`LICENSE`、`ic_gvins/package.xml`、`ic_gvins/launch/ic_gvins.launch`、`ic_gvins/ROS/fusion_ros.cc` 与 `ic_gvins/ic_gvins/ic_gvins.cc`。
- **通读：** 已完成
- **核对的提交：** `644eed9e02c1239d6788f5b19123559735ca1b9e`
- **README：** https://github.com/i2Nav-WHU/IC-GVINS/blob/644eed9e02c1239d6788f5b19123559735ca1b9e/README.md
- **维护方短描述：** A Robust, Real-time, INS-Centric GNSS-Visual-Inertial Navigation System
- **文档段落：** 入门指引、评测说明、数据入口说明
- **核对结论：** 该仓库是武汉大学 i2Nav 研究组开源的以惯性导航为中心的 GNSS-视觉-惯性紧耦合实时导航系统（IC-GVINS），对应 IEEE RA-L 2022 同名论文。系统以 ROS 功能包 `ic_gvins`（可执行节点 `ic_gvins_ros`）为入口，由 `FusionROS::run()` 读取 YAML 配置并订阅 IMU、GNSS 与相机图像话题，将时间戳转换至 GPS 周秒后送入 `GVINS` 核心引擎，在 Ceres Solver 因子图优化框架中融合考虑地球自转补偿的 IMU 预积分、视觉重投影与 GNSS 因子，并通过 `DrawerRviz` 发布可视化结果。仓库采用 GPL-3.0 协议，依赖 Ceres 2.0/2.1、Eigen、TBB、glog、OpenCV 与 yaml-cpp；本次仅做静态源码与配置核对，未进行 catkin 编译或 rosbag 数据集运行测试。
- [ic_gvins/ROS/fusion_ros.cc](https://github.com/i2Nav-WHU/IC-GVINS/blob/644eed9e02c1239d6788f5b19123559735ca1b9e/ic_gvins/ROS/fusion_ros.cc)
- [ic_gvins/ic_gvins/ic_gvins.cc](https://github.com/i2Nav-WHU/IC-GVINS/blob/644eed9e02c1239d6788f5b19123559735ca1b9e/ic_gvins/ic_gvins/ic_gvins.cc)
- [ic_gvins/launch/ic_gvins.launch](https://github.com/i2Nav-WHU/IC-GVINS/blob/644eed9e02c1239d6788f5b19123559735ca1b9e/ic_gvins/launch/ic_gvins.launch)
- [ic_gvins/package.xml](https://github.com/i2Nav-WHU/IC-GVINS/blob/644eed9e02c1239d6788f5b19123559735ca1b9e/ic_gvins/package.xml)
