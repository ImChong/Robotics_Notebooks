# symao/vio_evaluation：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/symao/vio_evaluation
- **入库日期：** 2026-12-10
- **核对范围：** 在提交 `7befee92` 核对 `README.md`、`evaluate_euroc.py`、`compare_evaluate.py`、`align.py`、`associate.py`、`collect_pngs.py`、`orbslam/build.md` 及各算法目录下的 `run_euroc.py`（`msckf`、`smsckf`、`orbslam`、`svo2`、`vins`）
- **通读：** 已完成
- **核对的提交：** `7befee925b3394f10825309a5ada96ca2fa89c47`
- **README：** https://github.com/symao/vio_evaluation/blob/7befee925b3394f10825309a5ada96ca2fa89c47/README.md
- **维护方短描述：** Compare state-of-the-art VO/VSLAM/VIO packages in EuRoC datasets. Algorithms include VINS, MSCKF, ORB-SLAM, SVO2 etc.
- **文档段落：** 评测说明、数据入口说明
- **核对结论：** 该仓库是一套面向 EuRoC MAV 数据集（MH_01–MH_05、V1_01–V1_03、V2_01–V2_03）的 VO/VSLAM/VIO 开源算法批处理运行与轨迹精度对比工具链，覆盖 VINS-Mono（单目+IMU，关闭回环）、S-MSCKF（双目+IMU）、ORB-SLAM2（双目，关闭回环）、SVO2（双目）及维护者自研 MSCKF 实现。各子目录 `*/run_euroc.py` 分别调用 ROS `roslaunch` + `rosbag play`（VINS-Mono 与 S-MSCKF）或无 ROS 可执行程序（ORB-SLAM2、SVO2、MSCKF）生成 `out_*.txt` 轨迹文件；`evaluate_euroc.py` 通过 `associate.py` 进行时间戳配对并调用 `align.py` 中的 Horn 闭式刚体对齐计算绝对轨迹误差（ATE RMSE）与单帧耗时统计（输出 `result.csv` 与 `traj_*.png`），最终由 `compare_evaluate.py` 汇总多算法 `ate.csv` 与同图对比轨迹。仓库未附带许可证文件（`license` 为 `None`），脚本采用早期 Python 2 语法风格（如 `dict.keys().sort()`、`np.matrix` 与硬编码作者本地路径），且未包含各待测 SLAM 算法源码本体。
- [README.md](https://github.com/symao/vio_evaluation/blob/7befee925b3394f10825309a5ada96ca2fa89c47/README.md)
- [evaluate_euroc.py](https://github.com/symao/vio_evaluation/blob/7befee925b3394f10825309a5ada96ca2fa89c47/evaluate_euroc.py)
- [compare_evaluate.py](https://github.com/symao/vio_evaluation/blob/7befee925b3394f10825309a5ada96ca2fa89c47/compare_evaluate.py)
- [align.py](https://github.com/symao/vio_evaluation/blob/7befee925b3394f10825309a5ada96ca2fa89c47/align.py)
