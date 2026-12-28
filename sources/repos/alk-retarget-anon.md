# ALK Retarget（匿名可复现仿真实现）

- **类型：** repo
- **仓库：** <https://github.com/ThoughtToTorque/alk-retarget-anon>（arXiv v1 的 Data availability 直接链接）
- **论文：** <https://arxiv.org/abs/2612.41192v1>；[论文归档](../papers/alk_retarget_arxiv_2612_41192.md)
- **固定版本：** `c1d37506038ed914f5588e1865b3c02f5762e8ac`（2026-12-28 实际 shallow clone 并核对）
- **许可：** MIT（LICENSE、pyproject.toml 已核）
- **核查范围：** README、docs/CODE_MAP.md、docs/REAL_ROBOT_CONTROL.md、docs/VLM_SETUP.md、alkbench/NOTES.md、simtasks/TASKS.md、alkbench 的 ALK/Procrustes/registration 与 pipeline/retarget_runner.py 源码；可见各 campaign、baseline、stats 模块。
- **发布边界：** 匿名仓库公开完整仿真实验方法/基线/任务与统计代码；README 明确未含全量 per-rollout 结果、表格及 demo 原始视频，scene pairs 按 seed 再生；正式接受后拟发布评测记录，真机数据另请求。真机控制参数见 docs/REAL_ROBOT_CONTROL.md，实际 UR3 驱动不在仓库内。

## 运行入口及实际模块

- `pip install -e .`（Python≥3.8；robosuite==1.4.1、mujoco==3.2.3；固定依赖是 seed 可复现的条件），headless EGL / CPU 可安装 OSMesa。默认 quickstart 是 oracle 仿真、不需 VLM、API key、GPU 权重与数据下载。
- `python demo/quickstart.py --task nut_loosen --seed 1000`、`python demo/mini_benchmark.py`（5任务×4 seed×3 方法仅演示统计）
- `pipeline/retarget_runner.py::run_pair` 调 `ensure_pair`、`ensure_demo`（生成场景和 scripted demo），读取 `simtasks/capture.py::load_capture`，调用 `pipeline/perception.py::perceive`，通过 `alkbench/candidates.py::compute_candidates` 从真值 mask 和 RGB-D 求候选。
- `pipeline/oracle.py::solve` 产生离散选择、ALK 四点与抓点区域；`alkbench/alk.py::alk_from_candidates`、`build_alk` 可构造两侧质心。仿真大规模 oracle 不应描述成 VLM 实际推理。
- `alkbench/procrustes.py::procrustes`（Kabsch、det+1）、`registration.py::bounded_registration` 或 `adaptive_registration`；`retarget_waypoint_dicts` 调 `alkbench/retarget.py::retarget`。注意 `run_pair(adaptive=True)` 同时启用 auto depth prior；论文推荐的纯 selective widening 是 `pipeline/campaign_g.py` 的 `_selective_factory` 配置，须按该 campaign 区分。
- `simtasks/motion.py::execute_waypoints`（OSC、demo gripper schedule）→ `simtasks/envs.py::success_checker`（仿真 GT settled pose）→ `_save_result` JSON → `stats/aggregate.py`、`stats/tests.py`（Wilson/配对检验）。
- 真实 VLM path 通过 `VLMSolver.solve` 与 campaign 驱动，本地 OpenAI 兼容 endpoint；文档 Qwen3-VL-32B-Instruct-FP8 权重约35.5GB，与 Gemma-3-27B-IT-FP8 动态版分别服务，单卡8GB不是已验证复现配置。论文两模型结果来源作者。

## 独立测试边界

2026-12-28 在 Python 3.12、NumPy 2.3.5、SciPy 1.17.0 环境实际运行 `pytest -q -rs --ignore=tests/test_pour_criterion.py`：112 passed、1 skipped（需本地真实 VLM endpoint）。初次全量收集因 `imageio` 未安装在 `test_pour_criterion.py` 导入时中止，因此排除该仿真相关测试文件；未安装 pinned simulator 或复跑 rollout。测试覆盖发布源码的几何、配准、baseline contract 与统计模块，不等于论文实验复现。

## 硬件文档

文档说明125 Hz 导纳速度控制、M/D 参数与速度限幅；位置误差在 waypoint 开始读取实测 TCP 后用指令 twist 积分，进入下一点再从机械臂读取，不能误称所有控制 tick 都更新实测位置。参数应在自身机械臂、F/T坐标、力矩限幅和安全流程重新验证；仿真 OSC 不运行该真机回路。

## 对 wiki 的映射

- [ALK Retarget](../../wiki/entities/paper-alk-keypoint-retargeting.md)
