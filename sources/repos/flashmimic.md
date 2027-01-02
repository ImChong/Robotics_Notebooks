# FlashMimic 开源实现

- **代码：** <https://github.com/caozx1110/FlashMimic>；[固定提交 aa842c9af8d10c030ee27feb43205a1ef9adce24](https://github.com/caozx1110/FlashMimic/tree/aa842c9af8d10c030ee27feb43205a1ef9adce24)
- **论文：** <https://arxiv.org/abs/2612.45543v1>；**项目：** <https://flashmimic.github.io/>；**权重：** <https://huggingface.co/caozx1110/FlashMimic>
- **许可：** Apache-2.0；第三方 BONES-SEED（gated）、LAFAN1、GRAIL、mesh 与 T800 资产依各自条款。
- **核对范围：** README、pyproject、权重 registry、配置、INSTALLATION / DATA_PREPARATION / TRAINING_AND_EVAL / DEPLOYMENT_G1 相关章节，实际源码 cli/train、runner、algo.FlashSAC、mdp.decode、部署 obs builder / export / Sim2Sim / State_FlashMimic C++入口及 Makefile、CI；未声称逐文件通读全部源码。
- **通读：** 已完成

## 实现与运行入口

| 入口 | 工作 |
|---|---|
| flashmimic-prepare-data | 120 Hz CSV 过滤/stride4→30Hz→50Hz FK，manifest + mmap + core-index；129785 raw-filter、129780 packed、129430 active，blacklist 针对 packed index |
| flashmimic-train | cli/train.main → run_training → TrainingRunner → direct TorchEnv or native wrapper；FlashSAC.advance 先 inference，worker stream 更新，env graph replay，PER sample event 后写 ring，wait worker 后 commit；必要时第二次 learner update |
| flashmimic-export | cli/export.main 加载 deploy/export_onnx.py；fold Welford，静态 [1,1749]→[1,29]，可选含 decoder 输出 |
| flashmimic-sim2sim | deploy/sim2sim_mujoco.py / sim2sim_core.py；独立 CPU MuJoCo 与配置验收 |
| State_FlashMimic | C++17 unitree_rl_lab；enter/50Hz thread、MotionPack、build_observation、run_onnx_inference、decode 和有限状态回退；真实执行依赖外部 SDK 与硬件 |

本次完成 98 Python AST 检查，官方 make cpp-test 中零依赖 C++17 controller core/motion-pack 测试通过，adapter yaml-cpp 测试依赖缺失跳过；三个 config check 因缺 torch 未运行完。两个官方 ONNX 和两个 YAML 四份 hash 校验、8 合成输入两 ONNX actions max abs diff 0；官方 deploy YAML 校验 ok 并警告 torque guard、joint clamp 关闭。未安装完整 UniLab/torch/MJWarp，未复现训练、GPU 仿真、实机或原作者指标。配置默认可用自定义少量数据；完整库需上游 gated 资源、约72GiB npz+72GiB mmap、24–32GB GPU 和≥64GiB host RAM；8GB RTX3070 没有官方全库训练配置。只运行离线验证，不向真实机器人下发动作。

## 2027-01-02 增量核查

- 固定代码：<https://github.com/caozx1110/FlashMimic/tree/c63c3c1f2b254f60522e3f12a913d4db226c3cdb>；[与旧版本比较](https://github.com/caozx1110/FlashMimic/compare/aa842c9af8d10c030ee27feb43205a1ef9adce24...c63c3c1f2b254f60522e3f12a913d4db226c3cdb)，5 次提交。
- 新增配方及实现：README、TRAINING_AND_EVAL、g1_h200_45m / 15m、g1_rtx4090_15m YAML；核对 builder.py、demo_pack.py、sim2sim_core.py、unitree_rl_lab INTEGRATION.md。短时使用 paired_1x critic；45 min 使用 dense critic，Muon 仅 actor，2044D critic time_left、actor/ONNX 不变。报告指标与旧论文区分。
- CPU demo 首次可直接生成三条 LAFAN1 G1 参考，mesh-free fallback 去除视觉 mesh 项而保留 MJCF 原始 primitive 碰撞几何；未进行等价性实测。C++17 更新 yaw 重新对齐、shared ORT、阻尼同步，非新增实机实验。
- 本次未训练、未运行真实策略、未连接硬件；历史独立测试保留在上文，不冒充新版运行验证。HF API 确认 revision 未变、仍只公开 1.5 h 仿真默认权重。

- [wiki 实体](../../wiki/entities/paper-flashmimic.md)
