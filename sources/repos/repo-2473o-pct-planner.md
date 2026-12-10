# 2473o/PCT_planner：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/2473o/PCT_planner
- **入库日期：** 2026-12-10
- **核对范围：** 上游仓库主页与 `2a8dbe39540970b3cdb6bad7ffd568b57bb20752` 提交下的 `README.md`、`build_3rdparty.sh`、`launch_tomography.sh`、`launch_pct_planner_node.sh`、`pct_planner/package.xml`、`pct_planner/setup.py`、`pct_planner/launch/planner.launch.py`、`pct_planner/pct_planner/planner_node.py`、`pct_planner/pct_planner/planner_wrapper.py`、`tomography/package.xml`、`tomography/setup.py`、`tomography/tomography/tomography_node.py` 与 `tomogram_rsc/package.xml`。
- **通读：** 已完成
- **核对的提交：** `2a8dbe39540970b3cdb6bad7ffd568b57bb20752`
- **README：** https://github.com/2473o/PCT_planner/blob/2a8dbe39540970b3cdb6bad7ffd568b57bb20752/README.md
- **维护方短描述：** 3D navigation based on point cloud tomography
- **文档段落：** Others / Alex Change log、Overview、Citing、Prerequisites、Build & Install、Run Examples、License
- **核对结论：** 该仓库为面向 `Ubuntu 22.04` + `ROS 2 Humble` + `CUDA 12.8` 的 `PCT_planner` 适配分支（默认分支 `feat/ros2pkg`），基于点云断层重建（tomography）进行多层三维结构全局导航。工程分为 `tomography`（`ament_python` 点云断层建图节点 `tomography_node`）、`pct_planner`（`ament_cmake` + `pybind11` 编译 `a_star` / `ele_planner` / `traj_opt` / `py_map_manager` 扩展并提供 `planner_node`）与 `tomogram_rsc`（资源包）三部分；根目录 `build_3rdparty.sh` 用于构建 `cJSON 1.7.19`、`gtsam 4.2`、`osqp 1.0.0`、`pcl 1.15.1`。仓库根目录 `LICENSE` 与 `README.md` 声明源码采用 GPLv2，而 `tomogram_rsc/package.xml` 标注为 `Apache-2.0`，`pct_planner/package.xml` 与 `tomography/package.xml` 仍保留 `TODO: License declaration`。
- [README.md](https://github.com/2473o/PCT_planner/blob/2a8dbe39540970b3cdb6bad7ffd568b57bb20752/README.md)
- [pct_planner/pct_planner/planner_node.py](https://github.com/2473o/PCT_planner/blob/2a8dbe39540970b3cdb6bad7ffd568b57bb20752/pct_planner/pct_planner/planner_node.py)
- [pct_planner/pct_planner/planner_wrapper.py](https://github.com/2473o/PCT_planner/blob/2a8dbe39540970b3cdb6bad7ffd568b57bb20752/pct_planner/pct_planner/planner_wrapper.py)
- [tomography/tomography/tomography_node.py](https://github.com/2473o/PCT_planner/blob/2a8dbe39540970b3cdb6bad7ffd568b57bb20752/tomography/tomography/tomography_node.py)
