# Isaac Sim 6.x 与 Isaac Lab 3.x 官方文档兼容核查

- **类型：** NVIDIA 官方文档及源码
- **版本：** Isaac Sim latest（页面最后更新 2026-12-18）、Isaac Lab main（页面最后更新 2026-12-23）；明确区分动态文档、正式发布与已列兼容组合。
- **文档：** <https://docs.isaacsim.omniverse.nvidia.com/latest/index.html>、<https://docs.isaacsim.omniverse.nvidia.com/latest/installation/compatibility.html>、<https://isaac-sim.github.io/IsaacLab/main/index.html>、<https://isaac-sim.github.io/IsaacLab/main/source/concepts/physics_backends.html>
- **代码：** <https://github.com/isaac-sim/IsaacSim>、<https://github.com/isaac-sim/IsaacLab>
- **通读：** 已完成
- **核对范围：** 两文档首页核心正文（工作流、生态定位与许可证）、Isaac Sim 的 Cross-product compatibility 正文及版本选择表、Isaac Lab 的 Physics Backends 正文，核查 Lab main 的 `scripts/tutorials/03_envs/run_cartpole_rl_env.py`（blob 006086ef56a3172831d5b729bd677a95578bab45）；未读全套数百篇 API、安装/迁移及各任务教程，也未启动 GPU 仿真或执行策略。
- **许可：** Isaac Sim 源码 Apache-2.0；Isaac Lab BSD-3-Clause 与部分 Apache-2.0。资产、扩展、第三方库各自许可独立核查。
- **日期：** 2026-12-25

## 核心证据

| 组件 | Sim 6.1.0 | Sim 6.2.0 | Sim 6.3.0 |
|---|---|---|---|
| Newton | 1.5.0 | 1.6.1 | 1.9.0 |
| ROS workspace | IsaacSim-6.1.0 | IsaacSim-6.2.0 | 未列验证发布 |
| Isaac Lab | v3.0.0-EA | v3.0.0-GA | 未列配对 |

此表为官方页面公开配对，不据此宣布所有 release 已安装验证；Isaac ROS 按其单独兼容表，不能推断未列组合。Sim 的共享 USD 场景可用于资产导入、场景配置、SDG、SIL；Lab 负责并行环境、训练与评测，而 Lab 3.x 的 Newton 或 OvPhysX 后端无需 Omniverse Kit。

Lab main Physics Backends 列 Isaac Sim PhysX（TGS/PGS）、Newton（Warp-native，MJWarp/Kamino/VBD/MPM）、OvPhysX（无 Kit 的 PhysX，USD 配置；不能在同一进程混用 Kit）。后端支持按任务 preset 决定，策略跨后端需核对 joint/body 顺序、观测与动作约定和闭环表现。

Cartpole 教程实码用 `parse_env_cfg`、`launch_simulation(env_cfg, args_cli)`、`instantiate(env_cfg)`，每 300 个环境 step 重置，随机 effort 进入 env.step，得到 obs/reward/terminated/truncated/info；并未训练策略。

## 对 wiki 的映射

- [Isaac Sim](../../wiki/entities/isaac-sim.md)
- [Isaac Lab](../../wiki/entities/isaac-lab.md)
