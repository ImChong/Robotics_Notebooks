# Lagrange 官方源码

- **类型：** repo
- **代码：** [PoirotJin/Lagrange](https://github.com/PoirotJin/Lagrange)
- **核查版本：** [v0.1.0-arxiv / afb354d](https://github.com/PoirotJin/Lagrange/tree/afb354d0b7927bfcf3dc4c8a0328724c19c6f6fc)，2026-12-23 核查。该 Git 标签下 `pyproject.toml` 的包版本为 1.5.0。
- **代码许可证：** [Apache-2.0](https://github.com/PoirotJin/Lagrange/blob/v0.1.0-arxiv/LICENSE)
- **论文：** [arXiv v1 归档](../papers/lagrange.md)
- **项目入口：** 原文指向此仓库。仓库主页字段为空，核查时未见独立项目站或 GitHub Release 附件。

## 公开目录与入口

| 用途 | 入口 | 核对内容 |
|---|---|---|
| 环境与资产检查 | `lagrange doctor`、`lagrange/assets.py`、`locks/requirements-gpu-mjw41.txt` | 外部机器人 XML 与引用网格由读者提供，`LAGRANGE_ASSET_ROOT` 指向资产目录；训练清单记录路径与 SHA-256。锁文件记录 RTX 5880 Ada 的参考依赖。 |
| G1 训练 | `lagrange train g1-4topo`、`lagrange/cli.py`、`lagrange/training/lifecycle.py`、`lagrange/tasks/builtins.py` | 内置 G1-29DoF 任务直接定义三个桶，GPU 探测使用 30 步；环境用共享流。README 的 G1-23DoF YAML 是另一任务。 |
| 通用编译 | `humalab/scene/compiler.py`、`scripts/run_m3_compiler_and_guard_ablation.py --part compiler` | `SceneCompiler.compile` 实现分区选择，M3 检查同成本模型的贪心与 Pareto DP，以及移除凸碰撞成本后的变化。 |
| 运行时与扩容 | `humalab/core/bucketed_env.py`、`humalab/core/sim_env.py`、`humalab/contact/adaptive_budget.py` | 动作分发、GPU 仿真与张量汇总、采样边界的单桶容量检查及重建。 |
| 验证脚本 | `scripts/run_p0_3_multiresize_stress.py`、`scripts/run_m3_compiler_and_guard_ablation.py`、`scripts/verify_m4_gpu_resume.py`、`tests/` | 脚本覆盖逐级扩容、编译与容量控制消融和 GPU 断点续训；JSON 结果由脚本生成。 |
| 评测与导出 | `lagrange eval`、`lagrange export`、`lagrange sim2sim` | 使用本地训练产生的 checkpoint；README 的 ONNX 等输出路径属于导出产物。 |

## 发布范围

公开仓库含编译器、仿真运行时、训练与评测代码、配置、基准脚本、测试和部分部署接口。核查的标签文件树与 Releases 中未见论文的完整外部机器人资产、数据集、训练权重、原始逐种子日志或逐表结果包。代码许可证适用于仓库代码，外部资产须遵守各自的授权。这里核验的是入口与源码，论文的 GPU 数值来自作者报告。
