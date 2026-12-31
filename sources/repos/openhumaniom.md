# LogosIntelligenceLab/OpenHumaniom

- **URL：** <https://github.com/LogosIntelligenceLab/OpenHumaniom>
- **固定版本：** 4c7876f127021b00da6f07dd9424f45937422961
- **开源：** Apache-2.0 代码与 base 权重；第三方各自许可。
- **核对范围：** 2026-12-31 固定版本完整 README、doc/model/architecture.md、doc/README.md、real_world/unitree_g1.md 的接口/部署/RTC、finetuning.md 的数据/前缀、部署入口与 G1 loader/contract、server 代码、HF base 与仿真模型卡；没有遍读所有 94MB 文件或下载大模型权重。
- **通读：** 已完成

## 运行入口与边界

训练检查入口 `humaniom.training.entrypoint`，统一训练任务 `humaniom/tasks/joint_vlm_video_action/trainer.py`；`deployment/__main__.py`、`deployment/model_server/unified.py:run_server` 依据模型 spec 加载，`humaniom/serve/loaders/g1_policy.py:load_policy` 检查模型、权重及目标 projection；`g1_contract.py` 校验 State44、native34、三相机和 Pose48。真机两机部署参考 `deployment/robots/unitree_g1/demo_split.py`；工作站 GPU 生成动作，板端通过 LogosDeploy v1.3 50Hz 身体跟踪。MuJoCo 离线验证另有 `tools/dev/g1_wbc_sim.py`，500Hz PD/50Hz WBC/30Hz 参考，不等同真实通信测量。

Base HF 固定 5205c17b32af4f1ec4f81e38a0ce10ddd3fb183c，16文件总11,181,621,217 bytes，约10.41GiB；仅用于微调，输出投影零初始化。发布 checkpoint 的代码、统计和相机几何应成套加载。SIMPLE 六任务单独权重、HumanoidArena 联合、HUMANO Joint 联合均已发现。README 未列真机最终上层策略权重公开下载；公开样例用于 debug 无独立留出集，完整预训练数据、optimizer 不随 base 提供。

独立执行本仓库无硬件 I/O 的 G1 contract 合成数据测试 6/6（48×48/44维接收、形状错误、NaN、占位状态非零、图像 dtype 错误拒绝），未启动网络推理/ROS/真机。

[技术博客](../sites/openhumaniom.md) · [对应实体](../../wiki/entities/openhumaniom.md)。
