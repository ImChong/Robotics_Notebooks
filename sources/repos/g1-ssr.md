# G1-SSR：前视相机与地形记忆的双向台阶运控 | G1-SSR: Front-View Perception and Terrain Memory for Bidirectional Stairs

- **仓库：** [官方分支](https://github.com/harryma03/g1-ssr) · [固定提交](https://github.com/harryma03/g1-ssr/tree/1c3e690b982e3b0985e0009fcd7dff3e3c6b49fd)。
- **核对范围：** 官方 README、任务配置、训练与评测入口、历史结果、可下载资产说明和许可。
- **通读：** 已完成
- **许可与归属：** CC BY-NC 4.0，第三方代码和资源遵循各自条款。来自 InstinctMJ SSR 的扩展，并列的 SuperMimic 代码和素材不能代指当前双向台阶方案。

| 固定源码 | 作用 |
|---|---|
| [scripts/stairs/train_bidirectional_ssr.py](https://github.com/harryma03/g1-ssr/blob/1c3e690b982e3b0985e0009fcd7dff3e3c6b49fd/scripts/stairs/train_bidirectional_ssr.py) | 按 scratch、legacy 或续训选择训练合同 |
| [src/instinct_mj/rl/stairs_ssr/bidirectional.py](https://github.com/harryma03/g1-ssr/blob/1c3e690b982e3b0985e0009fcd7dff3e3c6b49fd/src/instinct_mj/rl/stairs_ssr/bidirectional.py) | 配置课程、可见覆盖、双时间尺度优化 |
| [scripts/stairs/play_ssr.py](https://github.com/harryma03/g1-ssr/blob/1c3e690b982e3b0985e0009fcd7dff3e3c6b49fd/scripts/stairs/play_ssr.py) | 交互调试和旧合同导出 |
| [scripts/sim2sim/sim2sim_ssr.py](https://github.com/harryma03/g1-ssr/blob/1c3e690b982e3b0985e0009fcd7dff3e3c6b49fd/scripts/sim2sim/sim2sim_ssr.py) | 深度、本体历史和循环状态送 ONNX 后，经 PD 步进 |
| [docs/STAIRS_SSR_BIDIRECTIONAL.md](https://github.com/harryma03/g1-ssr/blob/1c3e690b982e3b0985e0009fcd7dff3e3c6b49fd/docs/STAIRS_SSR_BIDIRECTIONAL.md) | 旧版部署合同、诊断范围 |

旧版 Sim2Sim 脚本读取导出配置，从深度射线和本体历史构造推理输入，与循环 hidden 一起送入 ONNX Runtime；动作缩放后由 PD 带动 MuJoCo 步进。维护者记录的 RTX 4090 Stage 0 三轮容量诊断、10 项 CPU 测试及未训练 ONNX 六步验证，不是完成训练的往返成功率。未核实新版完整评测或真机；README 的 97% 跟踪与约 90% 未跌倒属于上游并列 SuperMimic 任务。

- **对 wiki 的映射：** [详情](../../wiki/entities/g1-ssr.md)
