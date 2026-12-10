# HansZ8/RoboJuDo：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/HansZ8/RoboJuDo
- **入库日期：** 2026-12-10
- **核对范围：** 固定提交 `70144b3ca9e1707d1cfeb2b80104c9b86bbde945` 下的 `README.md`、`pyproject.toml`、`requirements.txt`、`robojudo/pipeline/pipeline_cfgs.py`、`robojudo/pipeline/rl_pipeline.py`、`scripts/run_pipeline.py` 与 `scripts/run_tracker_pipeline.py`。
- **通读：** 已完成
- **核对的提交：** `70144b3ca9e1707d1cfeb2b80104c9b86bbde945`
- **README：** https://github.com/HansZ8/RoboJuDo/blob/70144b3ca9e1707d1cfeb2b80104c9b86bbde945/README.md
- **维护方短描述：** A plug-and-play deploy framework for robots. Just deploy, just do.
- **文档段落：** 入门指引、部署或推理说明
- **核对结论：** RoboJuDo（v1.5.0，FRoM-W1 项目组成部分）是一个将 Controller、Environment 与 Policy 三层解耦的人形机器人控制策略统一部署框架（支持 MuJoCo 仿真及基于 UnitreeCpp 的实机部署，覆盖 Unitree G1/H1 与 FFTAI Gr1T1）。其通过 `robojudo/pipeline/pipeline_cfgs.py` 中的配置类组织单策略（`RlPipelineCfg`）、多策略热切换（`RlMultiPolicyPipelineCfg`）与运动跟踪插值切换（`RlLocoMimicPipelineCfg`），已内置 ASAP、BeyondMimic、TWIST、KungfuBot2、ProtoMotions 等多种策略支持。标准 CLI 入口 `scripts/run_pipeline.py` 与 `scripts/run_tracker_pipeline.py` 基于 `ConfigManager` 实例化对应管线，在主循环内按 `policy.freq` 节拍依次执行环境观测更新、控制器指令读取、`PolicyWrapper`（含 `DoFAdapter` 关节顺序重排）推理、`env.step(pd_target)` 及实机超帧看门狗检查。README 标注 CC-BY-NC-4.0 / CC-BY-4.0 徽标，实际商业使用前须以仓库根目录 `LICENSE` 全文为准。

## 已核对的关键文件

- [pyproject.toml](https://github.com/HansZ8/RoboJuDo/blob/70144b3ca9e1707d1cfeb2b80104c9b86bbde945/pyproject.toml)
- [robojudo/pipeline/pipeline_cfgs.py](https://github.com/HansZ8/RoboJuDo/blob/70144b3ca9e1707d1cfeb2b80104c9b86bbde945/robojudo/pipeline/pipeline_cfgs.py)
- [robojudo/pipeline/rl_pipeline.py](https://github.com/HansZ8/RoboJuDo/blob/70144b3ca9e1707d1cfeb2b80104c9b86bbde945/robojudo/pipeline/rl_pipeline.py)
- [scripts/run_pipeline.py](https://github.com/HansZ8/RoboJuDo/blob/70144b3ca9e1707d1cfeb2b80104c9b86bbde945/scripts/run_pipeline.py)
- [scripts/run_tracker_pipeline.py](https://github.com/HansZ8/RoboJuDo/blob/70144b3ca9e1707d1cfeb2b80104c9b86bbde945/scripts/run_tracker_pipeline.py)
