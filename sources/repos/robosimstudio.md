# RoboSimStudio

> 来源归档

- **标题：** RoboSimStudio
- **类型：** repo
- **来源：** UC Berkeley AUTOLab 与 NVIDIA 团队
- **链接：** <https://github.com/robosimstudio/robosimstudio>
- **项目页：** <https://robosimstudio.github.io/>
- **技术报告：** <https://arxiv.org/abs/2610.18835>
- **入库日期：** 2026-10-15；补充核查：2026-10-16
- **许可证：** Apache-2.0
- **一句话说明：** 面向机器人操作 Real2Sim 的开放交互式 GPU 仿真工具包，可由人或编码 Agent 根据真实任务视频搭建、检查并调整物理场景。
- **沉淀到 wiki：** 是 → [wiki/entities/robosimstudio.md](../../wiki/entities/robosimstudio.md)

---

## 开源状态核查

| 项 | 结论 |
|----|------|
| **代码** | **已开源** — 官方 GitHub 仓库公开，Apache-2.0 |
| **项目页** | <https://robosimstudio.github.io/> |
| **技术报告** | <https://arxiv.org/abs/2610.18835> |
| **核心组件** | Newton、Warp、MuJoCo Warp；项目页演示将 Newton 中的刚体仿真与 SuperDex 海绵软体 FEM 耦合 |
| **示例** | 仓库提供 examples/；README 给出由 Codex 或 Claude Code 根据任务指令和本地视频创建仿真环境的提示词范例 |

## README 摘要

官方 README 将 RoboSimStudio 描述为开放交互式 GPU 仿真工具包，可由人工或编码 Agent 重建真实机器人操作任务。它构建在 Newton、Warp 和 MuJoCo Warp 等组件上，并从 SuperDex、Isaac Lab、PyRoKi、Genesis、LeRobot 等项目汲取实现或模型资源。README 展示 48 个并排运行的操作任务场景；技术报告另介绍 18 个接触丰富操作任务仿真，二者口径不同，不应混为一个基准数量。

项目页与报告展示的代表性流程是：将双臂机器人擦拭任务的手机视频与一行提示交给 Claude 或 Codex；Agent 搭建场景、相机和物理模型，再由人检查、调整。海绵擦拭案例约 56 分钟完成可运行仿真。场景以 Newton 中的 MuJoCo Warp 处理手臂和刚体，并用 SuperDex FEM 模拟海绵形变。

报告还展示以仿真反馈迭代 Graph-as-Policy，并将改进后的策略部署到真机完成擦拭任务。真机运行暴露出支撑杆固定约束与实物不符的问题；调整约束后，仿真能够表现支撑杆移动和倾倒。该结果是具体任务演示，不代表对任意任务的仿真精度或 Sim2Real 成功率保证。

## 快速开始线索

官方 README 推荐查看 examples/，或让 Codex / Claude Code 克隆仓库，再根据任务描述和本地视频创建仿真环境。具体安装依赖、硬件要求与示例命令以仓库当前 README 和 examples 为准。

## 源码核查（2026-10-28）

阅读版本：[`d9b2e442fd86dd10b6e4659993a7febad4cf5ef9`](https://github.com/robosimstudio/robosimstudio/tree/d9b2e442fd86dd10b6e4659993a7febad4cf5ef9)。该版本的安装文档提供 CPU 运行路径，不能把整个工具包限定为 GPU-only；具体示例的依赖另行判断。

| 入口或模块 | 核查内容 |
|----|----|
| [`examples/00_getting_started/00_hello_world.py`](https://github.com/robosimstudio/robosimstudio/blob/d9b2e442fd86dd10b6e4659993a7febad4cf5ef9/examples/00_getting_started/00_hello_world.py) | `Scene.add` 声明物体并返回 `Ref`；`build` 得到 `Sim`；`run(150).sync()` 后读取方块位置，`rss.view` 打开 Studio。`MUJOCO_500HZ` 为 50 Hz 控制。 |
| [`robosimstudio/core/pipeline.py`](https://github.com/robosimstudio/robosimstudio/blob/d9b2e442fd86dd10b6e4659993a7febad4cf5ef9/robosimstudio/core/pipeline.py) | `ScenePipeline` 执行场景配置所组成的求解程序及批量状态读回；统一子步包含碰撞、求解和状态交换。 |
| [`examples/08_demos/wipe_the_bar/`](https://github.com/robosimstudio/robosimstudio/tree/d9b2e442fd86dd10b6e4659993a7febad4cf5ef9/examples/08_demos/wipe_the_bar) | `bar.py` 设置 MuJoCo / SuperDex 与接触驱动的污迹磨损，`routine.py` 定义任务，入口创建场景并启动 Studio。抓稳后 latch 约束海绵局部节点，松爪解除；支撑在该示例中固定。 |

最小示例运行 `uv run examples/00_getting_started/00_hello_world.py`。擦拭示例运行 `uv run --extra superdex python examples/08_demos/wipe_the_bar/wipe_the_bar.py`，其 README 指明 Python 3.12 与 GPU。此处为静态源码阅读，并未在本次 ingest 中运行或复现。

## 后续源码核查（2026-12-31）

官方论文未再修订，仍为 arXiv v2。仓库最新已核对提交为 [`c418751a39d524c67cb117af9ba20bb1f27c5efb`](https://github.com/robosimstudio/robosimstudio/tree/c418751a39d524c67cb117af9ba20bb1f27c5efb)，日期 2026-12-08；[`robosimstudio/_version.py`](https://github.com/robosimstudio/robosimstudio/blob/c418751a39d524c67cb117af9ba20bb1f27c5efb/robosimstudio/_version.py) 版本为 0.1.0。README 最新标题图标注二十项并行场景展示，不能与论文 18 个仿真示例直接等同。README 标记 2026-11-13 在 CoRL 2026 Late Breaking Results 展示并成为 PhysWM Workshop Best Paper Finalist；这是作者公告，不是论文正式主会录用证据。

| 新增核查入口 | 实际行为 |
|---|---|
| [`robosimstudio/specs/run.py`](https://github.com/robosimstudio/robosimstudio/blob/c418751a39d524c67cb117af9ba20bb1f27c5efb/robosimstudio/specs/run.py)、[`scripts/bench_run.py`](https://github.com/robosimstudio/robosimstudio/blob/c418751a39d524c67cb117af9ba20bb1f27c5efb/scripts/bench_run.py) | 默认 free clock，单环境图策略计算时仿真可继续推进；lockstep 只在图策略发出模拟请求、等待控制步或结束时推进，减少主机推理耗时对仿真步数的扰动。多世界 barrier 自身采用 lockstep。 |
| [`robosimstudio/record/recorder.py`](https://github.com/robosimstudio/robosimstudio/blob/c418751a39d524c67cb117af9ba20bb1f27c5efb/robosimstudio/record/recorder.py) | `begin` 先记录复位后的状态点，并注册步观察器；`_record_capture` 从 `last_context` 和共享 host snapshot 记录控制步，不另步进仿真。Graph blocking tool 内部控制步也可被记录。 |
| [`robosimstudio/record/store.py`](https://github.com/robosimstudio/robosimstudio/blob/c418751a39d524c67cb117af9ba20bb1f27c5efb/robosimstudio/record/store.py) | 原生 episode 存储包含 `steps.npz`、`capture.npz`（原始逐控制步状态）、`contacts.jsonl`（有接触对/冲量/distance 的带 step 记录）、`privileged.npz`（仿真真值）等。训练格式在转换层处理，禁止将 privileged 真值误作策略观测。 |
| [`tests/test_fix_core_record_handles.py`](https://github.com/robosimstudio/robosimstudio/blob/c418751a39d524c67cb117af9ba20bb1f27c5efb/tests/test_fix_core_record_handles.py) | 12 月 8 日针对复位步新增回归：构造含接触对的 mock env，记录 step 0 和 1，期望接触列表仅保留 1，状态列表保持两帧。 |

工程注意：reset 到首控制步尚未执行碰撞求解，旧缓冲区可能来自上一 episode 或 warm-up。此次补丁将 `_record_capture` 接触分支额外限制为 `int(env.step_count) > 0`，不删除 step 0 的状态帧；仅正步数且存在接触对时附加记录。缺失 step 0 的接触数据不代表物体必然没有接触。旧数据复查应按 episode、step、版本号定位，不能把 `contacts.jsonl` 逐行当成稠密时序标签。

安装与入门仍以 [`examples/install.md`](https://github.com/robosimstudio/robosimstudio/blob/c418751a39d524c67cb117af9ba20bb1f27c5efb/examples/install.md) 与 [擦拭示例 README](https://github.com/robosimstudio/robosimstudio/blob/c418751a39d524c67cb117af9ba20bb1f27c5efb/examples/08_demos/wipe_the_bar/README.md) 为准：基础示例支持 CPU，SuperDex 海绵擦拭仍需要 GPU 与 Python 3.12。上述为固定版本源码、文档及回归测试的核读；另从源码 AST 提取未经改写的 `_record_capture`，用合成接触视图验证 step 0、1、2 的稠密状态点与稀疏接触记录（四个断言：只保留 step 1 接触行，状态步为 [0,1,2]，两个 shape ID 按预期读回）。未重跑 GPU 仿真、真机或完整上游测试。

## 对 wiki 的映射

- RoboSimStudio 工具页：[wiki/entities/robosimstudio.md](../../wiki/entities/robosimstudio.md)
- Newton 引擎：[wiki/entities/newton-physics.md](../../wiki/entities/newton-physics.md)
- SuperDex 软体物理组件：[Project SuperDex](https://github.com/facebookresearch/project_superdex)
