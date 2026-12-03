# Zeta0 官方实现 / Zeta0 Official Implementation

- **仓库：** [chenyizhi123/Zeta0 固定提交](https://github.com/chenyizhi123/Zeta0/tree/4c85e917584f9906e40afae916d320c0e479c60c)，2026-12-03 核对。
- **许可：** 仓库根代码 Apache-2.0；第三方代码、运行组件和权重分开检查，不涵盖数据集许可。
- **论文：** [arXiv v1 归档](../papers/zeta0_arxiv_2611_29277.md)。
- **项目：** [官方项目页归档](../sites/zeta0.md)。
- **数据：** [真机数据归档](../datasets/zeta0-real-dataset.md)。

## 发布与核验范围

- 上游 [v0.2.0 发布](https://github.com/chenyizhi123/Zeta0/releases/tag/v0.2.0) 指向腕部 D415 支架、G1 采集、两种底座的真机训练导出及 RTC 部署。仓库当前固定提交另有 GR00T N1.7 4090 回环评测记录。
- `scripts/train/predictive_world/prepare_sonic_lerobot_task.py` 是真机数据训练配置入口；部署采用 `psi.deploy.real_sonic_server`，真实客户端还需要 G1、GEAR-SONIC 与相机/手的配置。未核实论文各任务的已训练 ζ0 权重全部公开。π0.5 在发布代码中是预留宿主接口，不等于现成的第三条训练部署链。
- 已执行 `PYTHONPATH=src python scripts/deploy/mock_g1_client.py --in-process --cycles 12 --output /tmp/zeta0-mock.jsonl` 的等价命令：12/12 请求入队，第一轮前缀 0 步，后续为 6 步，未向机器人发命令。此处仅验证合成策略下的 wire protocol 与绝对时序动作队列，不验证真实模型、SSH/HTTP 网络、物理仿真或真机。
- 部署延迟对比需要核对范围：源码附录报告的新 GR00T N1.7 回环基准使用公开底座加新初始化适配器，未训练 ζ0，和论文 Ψ0 模型前向耗时不是同一测量。
