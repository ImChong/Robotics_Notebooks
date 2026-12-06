# Anvil-1 / anvil-rt

- **维护者：** Aryan Dhawan
- **仓库：** https://github.com/Aryan95614/anvil-rt
- **固定提交：** [e76961367eec439fbf43179a4054d12db97460e8](https://github.com/Aryan95614/anvil-rt/tree/e76961367eec439fbf43179a4054d12db97460e8)
- **作者报告：** https://aryanlikestocode.com/writings/anvil-1
- **权重入口（README 列出）：** https://huggingface.co/Aryan95614/pi05-libero-anvil-w8t ，未能独立核实下载。
- **代码许可证：** MIT；模型和基准资产另行遵守其许可。
- **核对范围：** 固定提交 README 的安装、架构、硬件及配对回归章节；对照 Cargo 工作区、CLI、策略运行入口、公开 Jetson 原始 JSON、AnvilBench 汇总与协议。
- **通读：** 已完成

原始 Jetson 记录 `brain/anvilbench/scorecards/jetson-edge-gauntlet/raw_v2/anvil1_w8a8_5step_2cam.json`：100 个动作块，MAXN_SUPER，未共跑模拟器，TensorRT FP16 SigLIP，p50 323.44 ms、p99 327.77 ms、内存峰值 4,828 MiB，与加载耗时 6.94 s 分开。AnvilBench 配对统计来自云端仿真，与 Jetson 计时分开。

- [唯一详情节点](../../wiki/entities/anvil-rt.md)
