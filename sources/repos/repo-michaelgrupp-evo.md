# MichaelGrupp/evo：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/MichaelGrupp/evo
- **入库日期：** 2026-12-10
- **核对范围：** 固定提交 `65146c52ccaddef77dabd25a5a465c54a2694602` 下的 `README.md`、`pyproject.toml`、`evo/cli/entry_points.py`、`evo/cli/ape.py`、`evo/main_ape.py`、`evo/main_rpe.py` 与 `test/run_all_demos.sh`。
- **通读：** 已完成
- **核对的提交：** `65146c52ccaddef77dabd25a5a465c54a2694602`
- **README：** https://github.com/MichaelGrupp/evo/blob/65146c52ccaddef77dabd25a5a465c54a2694602/README.md
- **维护方短描述：** Python package for the evaluation of odometry and SLAM
- **核对结论：** 该仓库为 Python 里程计与 SLAM 轨迹评测主流工具包 `evo`（GPL-3.0 许可，要求 Python >= 3.11），使用 `hatchling` 构建并在 `pyproject.toml` 注册 `evo_ape`、`evo_rpe`、`evo_traj`、`evo_res`、`evo_config`、`evo_ipython` 与 `evo` 等 CLI 入口。CLI 启动经 `evo/cli/entry_points.py` 按需懒加载解析器与命令模块（以保证 `argcomplete` 补全速度），随后由 `evo/cli/ape.py` 等加载并时间同步 TUM、KITTI、EuRoC MAV 或 ROS/ROS 2 bag 轨迹（通过 `rosbags` 纯 Python 读取），调用 `evo/main_ape.py` / `evo/main_rpe.py` 完成 SE(3)/Sim(3) 对齐（含单目尺度校正）与误差统计，并支持 Matplotlib、LaTeX/Excel 导出及 Rerun 可视化扩展。本次核对为静态源码检查，未执行安装或演示脚本测试。
- [README.md](https://github.com/MichaelGrupp/evo/blob/65146c52ccaddef77dabd25a5a465c54a2694602/README.md)
- [pyproject.toml](https://github.com/MichaelGrupp/evo/blob/65146c52ccaddef77dabd25a5a465c54a2694602/pyproject.toml)
- [evo/cli/entry_points.py](https://github.com/MichaelGrupp/evo/blob/65146c52ccaddef77dabd25a5a465c54a2694602/evo/cli/entry_points.py)
- [evo/main_ape.py](https://github.com/MichaelGrupp/evo/blob/65146c52ccaddef77dabd25a5a465c54a2694602/evo/main_ape.py)
