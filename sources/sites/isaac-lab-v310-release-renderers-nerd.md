# Isaac Lab 3.1.0 — 发布说明、渲染器与 NeRD

- **类型：** 官方 release / 技术文档
- **机构：** NVIDIA；Isaac Lab Project Developers
- **版本：** v3.1.0，2026-12-19 17:10 UTC 发布；Git tree `ea68a5be7af4e4bc6d8f9d8d24f51c2a189af278`
- **发布说明：** https://github.com/isaac-sim/IsaacLab/releases/tag/v3.1.0
- **渲染文档：** https://isaac-sim.github.io/IsaacLab/v3.1.0/source/concepts/renderers.html
- **NeRD 文档：** https://isaac-sim.github.io/IsaacLab/v3.1.0/source/how-to/neural_robot_dynamics.html
- **代码：** https://github.com/isaac-sim/IsaacLab/tree/v3.1.0
- **核对范围：** 完整 release 正文（含迁移、依赖、局限），两份版本化官方文档的全部正文、表格、代码示例与图注；检查 tag 树及实际录制、训练、独立/混合 solver 适配器和渲染 context。未逐像素审核渲染图片或播放 release 视频，未安装运行依赖、训练策略或测试 GPU。
- **通读：** 已完成
- **入库日期：** 2026-12-26
- **映射：** [Isaac Lab](../../wiki/entities/isaac-lab.md)，[官方仓库档案](../repos/isaac_lab.md)

## 发布证据

| 项 | 原文口径 |
|---|---|
| 版本依赖 | Sim 6.3、Python 3.12、PyTorch 2.11/CUDA 13.0、Warp 1.20.1、Newton 1.9.0、OVRTX 0.7.0、OVPhysX 0.8.1、LEAPP 0.9.0、可选 Newton Neural 0.1.0rc1 |
| MDP2 | 试验性融合 Warp kernel；支持的 Newton 配置完整环境步可 CUDA graph replay。Cartpole MDP 9×/完整步 3.3×；ANYmal-D 13×/1.3×；G1 10×/1.3×；Kuka–Allegro camera 3.9×/1.3× |
| Steel | 相对 Newton MJWarp 训练吞吐 Franka 开抽屉 2.5×、ANYmal-D 平地 1.7×，仅所列任务 |
| OptiX | 64×64 RGB 渲染吞吐，Franka cabinet 7.3×、G1 地形 7.9×、Kuka–Allegro 10×；release 汇总最高 14×，非完整训练吞吐 |
| 多样化任务 | reset 更换物体网格；Franka pick/place 每次采样 2–8 件物体，MJWarp/Steel，支持多任务和阶段组合 |
| 学习及感知 | RSL-RL SAC/FlashSAC、SuperMimic、视觉蒸馏、LEAPP；foveated camera、OVRTX LiDAR、实验 hydroelastic tactile；Kit-less XR（一环境，Linux x86） |
| 迁移 | Kit 执行路径、Isaac RTX、Kit/Rerun 可视化 3.2 计划移除；Mimic deprecated（新采数迁 AutoData）；actuator 与 solver limit 新字段分开；ONNX Warp-NN/TorchScript Torch，无自动 fallback；新 runner export API |

数值均为厂商发布报告，不能外推到其他任务/显卡。MDP2、NeRD、foveated、hydroelastic 仍有实验性接口。OVRTX 同配置共用 engine 时可能缺 lidar 更新/运动向量错误；不同 log_file_path 可分 engine，但增加启动与显存开销。RTX partition 15625 上限。

## 渲染

- Warp：轻量直接光照，RGB/albedo/depth/normals/semantic/instance，不提供 motion vectors；OptiX 同一内容硬件 BVH，刚体、不支持粒子/形变/Gaussian splats，忽略 use_cuda_graph。
- OVRTX：推荐的无 Kit RTX，path tracing / Minimal；Minimal 简化间接光传输，常量漫反射、纹理漫反射与全 MDL；HDR/ISP 需 path tracing。Isaac RTX 仍用于 Kit 遗留工作流。
- 文档同页对 OptiX ARM64/DGX Spark 支持存在冲突：顶部称不支持，详细节称 Linux ARM64 / DGX Spark 支持且需 OptiX 9.1 及 590 系以上驱动。不能只据本文确认 ARM；须实装兼容性复核。不能据此保证 RTX 3070 8GB。
- `BaseRenderer` 配置由 SimulationContext 注册复用，RenderContext 分组调用；eager 更新批量渲染，lazy 读取只刷新本相机。OVRTX 异步捕获返回上次图像，首帧/重置等新图，延迟一个 capture 而非固定一个 physics step；本体 state 仍实时。像素反投影须配套 capture metadata 的 pose/intrinsics/frame，不能拿当前 pose。
- 文档 Performance 节比较 Warp 与 RTX Minimal，Warp 最快、OVRTX 次之；OptiX 相对 Warp 的 release 图为特定刚体图片吞吐，口径不混用。

## NeRD

- 独立模型 `physics=newton_nerd` 替代一个机器人的动力学步，Newton 仍计算碰撞输入、拥有状态/控制/传感器，Lab 管理 reset/reward/obs/render；控制周期设 sim.dt、decimation=1、num_substeps=1，保持原控制周期。Franka reach、ANYmal C flat 为示例。
- 混合 `physics=newton_mjwarp_nerd` 预测机器人自由运动，MJWarp 数值解接触、其他物体及子步；Allegro 为示例。模型与 robot、步长、mass/inertia/COM/armature、自由运动模式 drive gains 等契约绑定。超训练覆盖/域随机化后不可默认可靠。
- Standalone 不提供关节反力/加速度，拒绝相关 IMU/PVA/wrench sensor；penetration-based 接触量非标定力值，外力不影响 standalone；两类拒绝 coupled-solver 条目。GPU torch.compile 依赖 Triton，Windows 缺 Triton 时不用 compile。
- 先数值仿真探索采集轨迹，数据按环境划分训练与验证，先拟合动力学再训练 RL，最后切回数值求解器评估策略。固定控制/机器人可重用 checkpoint，不是用真机数据训练的保证，更不是真机验证。

## 固定标签源码核查

- [record.py](https://github.com/isaac-sim/IsaacLab/blob/v3.1.0/scripts/neural/record.py) blob `fcdbe1670758ee04f1bb0a2280b1275ae8fef765`：独立注册的 model / recording cfg 解析，启动 ManagerBasedRLEnv；零 action 是外层占位，探索 term 生成 joint targets；循环 env.step，异常标记 dataset incomplete。
- [recording.py](https://github.com/isaac-sim/IsaacLab/blob/v3.1.0/source/isaaclab_neural/isaaclab_neural/record/recording.py) blob `2e1dd3828d5b3667ecaf43c59918c32014ba129a`：pre-step 状态/接触，post-step consumed controls、free acceleration（需要时）、finite/termination validity；TrajectoryWriter 写每环境连续 shard、episode starts。
- [train.py](https://github.com/isaac-sim/IsaacLab/blob/v3.1.0/scripts/neural/train.py) blob `5df71c9e503b02cc0bcfcd4f9d65ed8c46003cc1`：TrajectoryWindows.split、build_model、fit_normalization、LossOneStep、optimizer/cosine schedule；先 save，再 held-out：独立链 rollout joint error P50/P90/P99，混合模型 one-step error。
- [nerd_solver.py](https://github.com/isaac-sim/IsaacLab/blob/v3.1.0/source/isaaclab_neural/isaaclab_neural/physics/nerd_solver.py) blob `41b0bcaa890ddcaaf6b277aa9641b51a7c7a1b81`：[mjwarp_nerd_solver.py](https://github.com/isaac-sim/IsaacLab/blob/v3.1.0/source/isaaclab_neural/isaaclab_neural/physics/mjwarp_nerd_solver.py) blob `6d9c3b0dd80b1c18d0bbb4cfa5a953a881106359`：load_nerd → require_articulation → 构造 native solver → check_model，GPU capture 由 Lab 管理，内部 solver graph 关闭。物理契约不一致抛错。
- [base_renderer.py](https://github.com/isaac-sim/IsaacLab/blob/v3.1.0/source/isaaclab/isaaclab/renderers/base_renderer.py) 与 [render_context.py](https://github.com/isaac-sim/IsaacLab/blob/v3.1.0/source/isaaclab/isaaclab/renderers/render_context.py)：prepare_capture、render_batch、read_output、render_into_cameras；记录为静态调用核对，不是实测吞吐。
