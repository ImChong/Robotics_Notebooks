# Ψ0.1 图像世界模型 | Ψ0.1 Image World Model

- **仓库：** [Psi01-ImgWM](https://github.com/physical-superintelligence-lab/Psi01-ImgWM)，固定在 [6be03c8](https://github.com/physical-superintelligence-lab/Psi01-ImgWM/tree/6be03c8e6f92ae7bce3dc1ef87f532ad8eadc152)。
- **许可：** 根 LICENSE 为 OpenMDW-1.1；该 Cosmos-Framework 派生仓与其他模型及数据的许可证分别核对。
- **核对范围：** README、部署说明、服务入口、请求校验、图像生成及模型/数据清单；用 Python AST 对三条核心源码做语法检查。没有加载模型、调用 GPU 或连接真机。
- **通读：** 已完成

| 固定源码 | 可核对运行职责 |
|---|---|
| [serve_image_wm.py](https://github.com/physical-superintelligence-lab/Psi01-ImgWM/blob/6be03c8e6f92ae7bce3dc1ef87f532ad8eadc152/cosmos_framework/scripts/serve_image_wm.py) | 建立 Generator、相机及平台 Shot、监听服务，异步预热。默认端口 8016。 |
| [server.py](https://github.com/physical-superintelligence-lab/Psi01-ImgWM/blob/6be03c8e6f92ae7bce3dc1ef87f532ad8eadc152/cosmos_framework/inference/psix_wm/server.py) | 校验请求与门控，解析头视图 JPEG，调用生成器并返回最后一帧、时距和耗时。 |
| [generator.py](https://github.com/physical-superintelligence-lab/Psi01-ImgWM/blob/6be03c8e6f92ae7bce3dc1ef87f532ad8eadc152/cosmos_framework/inference/psix_wm/generator.py) | 构造采样批次，生成五帧片段、解码并裁回有效内容。 |

另核实 [Psi01 站点仓](https://github.com/physical-superintelligence-lab/Psi01/tree/64fd818ace14f7cb4bedff035f8810dd5d69f357)是静态网站；[Psi0](https://github.com/physical-superintelligence-lab/Psi0/tree/1911966ae832aede2bd6049e30e466edc1f27c84)的该快照仍是前代发布，HF 数据卡指向其中的 `README_PSI01.md` 当日打不开。勿据此把 ImgWM 单服务当作整套机器人策略。

- **对 wiki 的映射：** [Ψ0.1](../../wiki/entities/paper-psi-01.md)
