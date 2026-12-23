# NablaPO 训练库

- **代码：** [sailab-ai/NablaPO](https://github.com/sailab-ai/NablaPO)
- **版本：** [v0.1.1](https://github.com/sailab-ai/NablaPO/releases/tag/v0.1.1) · [核读源码 e5ff5c1](https://github.com/sailab-ai/NablaPO/tree/e5ff5c1f5f74b8cc39b2a02d2f85afdd47fa3d6f)
- **许可：** Apache-2.0；依赖和数据见仓库 `THIRD_PARTY_NOTICES.md`
- **论文：** [NablaPO v1](../papers/nablapo-2611-39503.md)
- **项目页：** [SAI Lab NablaPO](../sites/nablapo.md)
- **模拟器：** [NablaEngine](nablaengine.md)；也支持打补丁的 MuJoCo Warp
- **核对范围：** README、安装文档、LAFAN1 demo 配置与下载脚本、模型清单、训练入口、跟踪任务、仿真接口、窗口求导、动作目标和评测/导出入口。
- **通读：** 已完成

`scripts/setup_env.sh` 配置锁定依赖、NablaEngine 1.0.5、带伴随补丁的 MuJoCo Warp 和 Menagerie G1。训练环境为 Linux x86_64、Python 3.12、NVIDIA CUDA 12 驱动、CUDA 12.x `nvcc`（Blackwell 至少 12.8）及主机 C++ 编译器。引擎首次使用时编译；官方 G1 demo 峰值约 50 GB 显存，可缩减并行环境和 replay 容量。

`nablapo-train configs/demos/tracking_lafan1.toml` 经 `cli/train.py` 解析配置并调用 `core/trainer.py::Trainer.run`。跟踪任务读取 `LAFAN1_G1_DIR`，构建参考库及 `TrackingEnv`，经 `physics/engine.py` 接入 `nablaengine.jax_ffi.EnginePhysics`。`core/collector.py` 管理回放起点，`core/windows.py` 展开短窗，`core/targets.py` 构造和回归裁剪后的动作目标。`nablapo-eval` 可评测检查点，`nablapo-export-policy` 导出 `actor.npz` 与 `policy_spec.json`，NumPy loader 可读取自训导出文件。

预训练权重尚未开放：`src/nablapo/data/models.toml` 中 joystick 和 16 个 benchmark 策略为 `unpublished`，清单不收录使用受限数据训练的策略。LAFAN1、OmniRetarget 和 BONES-SEED 分别从上游取得；[LAFAN1 G1](../datasets/lafan1-g1.md) 公开下载且带许可限制，OmniRetarget robot-object 数据卡标注 MIT，[BONES-SEED](../datasets/bones-seed.md) 需申请访问且限学术非商用。仓库不打包这些动作数据。
