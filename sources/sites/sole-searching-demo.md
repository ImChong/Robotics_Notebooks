# SOLE 浏览器仿真 | SOLE Searching Official Demo

- **原文：** [官方主页与交互入口](https://genrobo.github.io/SOLE/#play) · [官方博客](https://www.generalrobotics.company/post/sole-searching-teaching-a-humanoid-where-its-safe-to-step)。
- **核对日期：** 2026-12-04；短链重定向至官方博客。检查了网页服务的 [入口脚本](https://genrobo.github.io/SOLE/demo/app.js)、[仿真 worker](https://genrobo.github.io/SOLE/demo/sole/sim_worker.js)、[感知 worker](https://genrobo.github.io/SOLE/demo/sole/perc_worker.js) 与模型文件。
- **运行范围：** 浏览器端提供 MuJoCo WASM、ONNX Runtime Web、29 关节策略与感知图。只使用公开网页交付物，未核实完整落足数据、训练仓、真实机器人部署包或模型再分发许可。

## 实测下载哈希与离线检查

| 浏览器交付文件 | 本次下载 SHA-256 |
|---|---|
| [policy.onnx](https://genrobo.github.io/SOLE/demo/assets/sole/policy.onnx) | 606dea7e92615d8d5b7ae86b13be3885dad72322e3c6a70dcd9046c9bf0da486 |
| [perception.onnx](https://genrobo.github.io/SOLE/demo/assets/sole/perception.onnx) | e68df548f4953c038b025e35222c6323ed80d9a1715820aaf3c59cc3ca425c20 |
| [perception_mem.onnx](https://genrobo.github.io/SOLE/demo/assets/sole/perception_mem.onnx) | e5dfc3f2adbe59b6dc4adc4017b630496baafe9d4ecfb9b609afc83dee812b1b |
| [perception_dec.onnx](https://genrobo.github.io/SOLE/demo/assets/sole/perception_dec.onnx) | dfc60e801e9a10849ec42f2e2eee256b8afcba0a412eb42cadf53080efbc0c9d |

用 ONNX Runtime 的 CPUExecutionProvider 分别对四图做一次零张量前向，均输出有限数。策略输入含 `obs_hist` 1×10×93、四通道 65×50 落足图、扫描和当前位姿及图龄，输出 29 维动作与八个二维查询点。完整感知图输出 65×50 高度与不确定度及四通道落足图。这里的哈希针对实际网络交付字节，不以 meta.json 内的 source 哈希代替。未运行浏览器闭环、GPU、全基准或任何硬件。
