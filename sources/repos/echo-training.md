# Gamma-Robot/ECHO：训练代码

- 地址：https://github.com/Gamma-Robot/ECHO
- 固定提交：49f0fe1c45a16a188e54e0e1ea70c6732146d2c6
- 核查日期：2026-12-29
- 许可证：Apache-2.0；CRA 子目录 MIT。
- 通读：README、训练入口、配置、MIAS/CRA 关键实现；源码 AST 102 文件通过。

训练采用 Python 3.10–3.13、uv 锁定依赖、mjlab/PPO。脚本 scripts/train.sh 用外部动作路径/排除列表，默认最多四 GPU。src/echo_tracking/scripts/train.py 选择 runner.learn；cra/online/train.py 通过冻结 prior rollout 训练 HierarchicalContextEncoder 与 ForwardDynamicsTransformer；cra/rl/runner.py 的 CraRunner / ContextVecEnv 加载冻结资产再训练残差。配置 cra_terrain 需地形动作，cra_ndr 有每手 0–1.5 kg 范围，与论文表 7 的 NDR 不同。公开仓树未见完整 .pt 训练权重或数据包。未执行训练。

- [ECHO 详情](../../wiki/entities/paper-echo-bfm.md)
