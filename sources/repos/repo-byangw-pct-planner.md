# byangw/PCT_planner：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/byangw/PCT_planner
- **入库日期：** 2026-12-10
- **核对范围：** 固定提交 `35cd73fd82bcd51bc538429294af7646b2a09815` 下的 `README.md`、`planner/build.sh`、`planner/scripts/plan.py`、`planner/scripts/planner_wrapper.py`、`planner/config/param.py`、`tomography/scripts/tomography.py` 与 `tomography/config/`。
- **通读：** 已完成
- **核对的提交：** `35cd73fd82bcd51bc538429294af7646b2a09815`
- **README：** https://github.com/byangw/PCT_planner/blob/35cd73fd82bcd51bc538429294af7646b2a09815/README.md
- **维护方短描述：** 3D navigation based on point cloud tomography
- **核对结论：** 该仓库为 IEEE/ASME TMECH 2024 论文《Efficient Global Navigational Planning in 3-D Structures Based on Point Cloud Tomography》的官方实现，将多层立体结构导航拆分为 `tomography/`（基于 CuPy 与 Open3D 将 PCD 点云切片重构为多层通行度与高程 Tomogram 并导出 `.pickle`）和 `planner/`（C++ 编译生成的 `a_star`、`ele_planner`、`traj_opt` pybind11 扩展库配合 Python ROS 节点 `planner/scripts/plan.py` 发布 3D 轨迹）。依赖环境为 Ubuntu >= 20.04、ROS Noetic、CUDA >= 11.7、CuPy 与随仓附带的 GTSAM 4.1.1；源码采用 GPL-2.0 协议，商用需联系作者授权。本次核对仅静态审阅构建脚本与源码，未编译 C++ 模块或运行 ROS 规划示例。
- [README.md](https://github.com/byangw/PCT_planner/blob/35cd73fd82bcd51bc538429294af7646b2a09815/README.md)
- [tomography/scripts/tomography.py](https://github.com/byangw/PCT_planner/blob/35cd73fd82bcd51bc538429294af7646b2a09815/tomography/scripts/tomography.py)
- [planner/scripts/planner_wrapper.py](https://github.com/byangw/PCT_planner/blob/35cd73fd82bcd51bc538429294af7646b2a09815/planner/scripts/planner_wrapper.py)
- [planner/scripts/plan.py](https://github.com/byangw/PCT_planner/blob/35cd73fd82bcd51bc538429294af7646b2a09815/planner/scripts/plan.py)
