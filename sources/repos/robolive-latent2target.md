# RoboLive 官方实现

- **类型：** repo
- **代码：** https://github.com/robolive-latent2target/RoboLive
- **固定版本：** [117c72ccc378fb0332ec1e8ea5e1dc0e91375874](https://github.com/robolive-latent2target/RoboLive/tree/117c72ccc378fb0332ec1e8ea5e1dc0e91375874)（2026-12-15）
- **论文：** https://arxiv.org/abs/2612.15093v1
- **项目页：** https://robolive-latent2target.github.io/
- **底座：** [Qwen3.8-Flash-Next-FP8](https://huggingface.co/Qwen/Qwen3.8-Flash-Next-FP8)（Qwen Community License 1.0）
- **许可证：** MIT；vendored LIBERO MIT，SGLang patch Apache-2.0，xArm6 模型 UFACTORY 另行许可。
- **核对范围：** README、LICENSE、environment.yml、训练 capture/frames/data/fit 入口、probe/locator/reads/geometry、Runner、planner schema/prompts/subgoal、控制日志、评估入口/评分、真机 backend/adapter/mock bridge、模型服务入口、评测 case 和权重文件；2026-12-29。
- **映射：** [论文详情](../../wiki/entities/paper-robolive-latent2target.md) · [论文](../papers/robolive-latent2target.md) · [站点](../sites/robolive-latent2target.md)

## 运行入口及开放边界

| 模块 | 真实入口与边界 |
|---|---|
| 服务 | `server/planner.sh` / `server/locator.sh`，同一冻结模型的两个服务，每个 2 GPU；locator patch 写入共享内存，由 CPU ProbeHead 读取。 |
| 训练 | `train/frames.py` / `train/capture.py` / `train/fit.py` / `train/evaluate.py`；原始缓存约 110 GB 不随库发布，运行中 recorder 未发布。 |
| 权重 | `probes/probe_joint.pt` 890836 B；`probes/probe_pl2_drawer.pt` 890640 B，另有两个初始化权重。 |
| 仿真 | `eval/closed_loop.py` / `eval/sweeps/pro/full300_cases.txt` / `eval/pro_score.py`，动态任务由 `bench/motion/gen.py` 与 `eval/motion_bench.py` 组织；LIBERO 约 617 MB 资产需要另行准备。 |
| 真机 | `eval/real_mission.py` → `robolive/env/real.py` → `adapter/xarm6/bridge_client.py`；`mock_bridge.py` 仅为模拟服务，生产 robot PC bridge 未提供。实际使用须另行实现、标定和安全验收。 |

## 核对发现

- 论文 5 步/80 token 与源码 `MAX_PLAN_STEPS=8`、`MAX_TOKENS=150` 不同；源码 locator 请求最多生成 1 token，目标读取仍来自注意力而非生成的坐标。
- README 明确发布探针还用过运行中采样（recorder 未发布）和 LIBERO-10 bank 种子 1/2。重新训练脚本剔除这些种子，与已发布权重不能精确对齐，不可宣称完全可复现。
- 源码 89 个 Python 文件 AST 通过；实际 CPU 源码断言：反投影、非法像素拒绝、边界深度拒绝、周期超期统计、合法计划解析、8 步上限、非独立 done 拒绝；另核验 15 suites、300 个唯一评估 case。未加载探针权重、启动 VLM、运行 GPU 仿真或真机。
