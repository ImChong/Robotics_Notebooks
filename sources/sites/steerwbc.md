# SteerWBC 官方项目与浏览器控制器

- **项目页：** <https://steerwbc.github.io/>
- **论文：** <https://arxiv.org/abs/2612.40660>
- **代码：** [SteerWBC/steerwbc.github.io 固定版本](https://github.com/SteerWBC/steerwbc.github.io/tree/fd8d09f8183f2917de217dda88df8003d257768f)（仅网页和可执行浏览器推理）
- **模型：** [浏览器使用的 policy.onnx](https://steerwbc.github.io/live/policy.onnx)，4,059,193 bytes；SHA256 852d03cfbab600139a2fab73a0769dfd040d5aa2b4b5b75d4e35a60993132c9c
- **通读：** 已完成
- **核对范围：** 官方 HTML 全部文字、图表、示范名称及入口；409 路径 Git tree、下载的 config.json、controller.js、sim-worker.js、playground.js、scenarios.js、policy.onnx、THIRD_PARTY_NOTICES 与固定树 blob 哈希相符。核心 controller、worker 及 ONNX 输入输出实际核对；未逐个观看所有视频、不宣称完整训练/闭环实机验证。
- **核验日期：** 2026-12-25

官网 Code Coming Soon 指完整研究代码尚未发布，但浏览器确实提供 29 维 ONNX actor、控制包装及 MuJoCo WASM + ONNX Runtime Web。未见官方训练工程、完整训练集、硬件部署 SDK 或项目独立许可；第三方 notices 不自动授权模型与自研代码再分发。浏览器可交互并不代表论文采用的全部实验环境开放。网页实际提供额外 root_and_feet / five_keypoints mask，共十种配置；论文报告八种，二者要区分。

## 接口实测

`config.json` 给出 556 维 policy（本体历史）、630 维 command、6 维 link_mask（float32）→ 29 维 action，归一化已内置。调用现场的 WebAssembly runtime，在 Node v24 CPU 以同一构造状态与静止目标分别对十种 mask 推理，10/10 输出 [1,29] 有限值；包装器同时检查 inactive slots 全零、四次子步输出有限。此为模型和接口单步 smoke，不是 MuJoCo 任务成功率、时延基准或真机部署。源码按名称映射关节而非硬件 ID，仿真从 29 组 servo 获取目标，勿直接照搬到 G1 的电机通信。

核对原文：[论文归档](../papers/steerwbc-arxiv-2612-40660.md)；[知识页](../../wiki/entities/paper-steerwbc.md)。
