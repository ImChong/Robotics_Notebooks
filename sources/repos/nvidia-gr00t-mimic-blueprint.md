# NVIDIA Omniverse synthetic-manipulation-motion-generation
- **来源：** <https://github.com/NVIDIA-Omniverse-blueprints/synthetic-manipulation-motion-generation/tree/be78013710543995b40a3a122294e6ab21699e67>
- **版本：** be78013710543995b40a3a122294e6ab21699e67
- **日期：** 2026-12-25 复核
- **通读：** 已完成
- **核对范围：** 完整 README、docker-compose.yml、launch.sh、generate_dataset.ipynb 所有 22 个 cells；关键辅助代码 app.py、cosmos_request.py、notebook_utils.py 完整，widgets 与 prompt 模板入口核对；底层外部 Isaac Lab、Cosmos 完整源码不在本仓，未运行 GPU 环节。
- **执行链：** 带标注 HDF5 → AppLauncher + gym + setup_async_generation + env_loop → 生成 HDF5 与语义分割/法线 → get_env_trial_frames 检查连续帧，encode_video 24 FPS → process_video → Flask /canny/submit/status/result → Cosmos Transfer1 → 增强 MP4。Notebook 并未写明增强视频和原 HDF5 的动作同步合并训练过程。
- **验证：** 提取原始纯 CPU get_env_trial_frames 函数，通过临时文件名测试连续帧/间断帧/过短序列，断言通过。未执行用户硬件、Cosmos 输入或训练。
- **风险：** host-network privileged Docker、无认证 Jupyter、debug Flask、TLS verify=False；禁止直接暴露公网。README 列 Isaac Sim、Lab、Lab Mimic、Cosmos 各许可，根目录未发现 LICENSE。
- **映射：** [GR00T-Mimic](../../wiki/entities/gr00t-mimic-blueprint.md)。
