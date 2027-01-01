# Roz：官方代码、运行契约与离线回归

- **类型：** repo
- **项目：** https://github.com/AlvinAi96/Roz
- **固定版本：** `bd1c1371fc32b52e8cde81fa7ea3559bb4afd258`（2026-12-31），包版本 1.1.0；MIT。
- **论文：** [技术报告归档](../papers/roz-open-source-robot-use-agent.md)
- **核对范围：** README、官方 architecture 核心工作流、信息边界文档全文、评测汇总及逐题 PDF 对照、CPU 示例、测试入口、许可；核读 `runtime/policy/__init__.py`、`interface.py`、`operations.py`、`program.py` 和 BEHAVIOR episode policy/评分分离入口、测试结果。未逐行审计四套仿真器的全部底层适配器，不是全面安全证明。
- **通读：** 未完成（全部仓库实现未逐行阅读；上述核心文件已核读）

## 一手链接

- [README](https://github.com/AlvinAi96/Roz/blob/bd1c1371fc32b52e8cde81fa7ea3559bb4afd258/README.md)
- [技术导读](https://github.com/AlvinAi96/Roz/blob/bd1c1371fc32b52e8cde81fa7ea3559bb4afd258/docs/architecture.md)
- [信息边界](https://github.com/AlvinAi96/Roz/blob/bd1c1371fc32b52e8cde81fa7ea3559bb4afd258/docs/development/information-access.md)
- [四基准报告](https://github.com/AlvinAi96/Roz/blob/bd1c1371fc32b52e8cde81fa7ea3559bb4afd258/docs/benchmarks/README.md)
- [Policy 请求入口](https://github.com/AlvinAi96/Roz/blob/bd1c1371fc32b52e8cde81fa7ea3559bb4afd258/src/roz/runtime/policy/__init__.py)、[Interface](https://github.com/AlvinAi96/Roz/blob/bd1c1371fc32b52e8cde81fa7ea3559bb4afd258/src/roz/runtime/policy/interface.py)、[Operations](https://github.com/AlvinAi96/Roz/blob/bd1c1371fc32b52e8cde81fa7ea3559bb4afd258/src/roz/runtime/policy/operations.py)、[受限程序](https://github.com/AlvinAi96/Roz/blob/bd1c1371fc32b52e8cde81fa7ea3559bb4afd258/src/roz/runtime/policy/program.py)
- [BEHAVIOR episode](https://github.com/AlvinAi96/Roz/blob/bd1c1371fc32b52e8cde81fa7ea3559bb4afd258/scripts/behavior/episode.py)
- [离线测试规范](https://github.com/AlvinAi96/Roz/blob/bd1c1371fc32b52e8cde81fa7ea3559bb4afd258/tests/README.md)、[CPU 示例](https://github.com/AlvinAi96/Roz/blob/bd1c1371fc32b52e8cde81fa7ea3559bb4afd258/examples/README.md)

## 固定版本与复现口径

报告明确 LIBERO-PRO 实测 `7e4402d70b84d738eb539f215380a8523ad34395`，另外三套 `c198b6467029bb5d774f4a20c0d05ce03d42e5d9`。当前检出版本不能视作同一运行。134 个回合公开结果表及录像，完整复现包保持私有；模型经 Codex CLI 在线调用，仿真资产和 SAM 3 权重需按各基准获取。初代代码项许可以 MIT 为准，第三方资产、模型和服务独立。

## 本次执行证据

- `python -m roz config`：四套 GPT-6.3 Astra medium/hybrid，限时分别 5400/480/1800/1800 秒。
- `python -m scripts.benchmarks`：40/50/34/50（174 个默认条目）；BEHAVIOR 只取前 10，生成 134 项实际清单。逐项检查两子目标 × 5 初态，实际 JSON SHA-256 `b3be29ce036509fa267f21ac7358baf76388ae50bcaece7ae4f4bfcc99f0cff2`，与作者发布一致。
- 选跑 `agent.test_access`、`agent.test_hybrid`、`agent.test_sensor_boundary`、`agent.test_unprivileged_memory`、`benchmarks.test_tool_permissions`、`benchmarks.test_evaluation_boundary`、`benchmarks.test_robotwin_descent.DescentTests.test_public_surface_only` 共 61 个 Python 测试方法。其中两个需要本地 socket 的方法（3 个子测试错误）因环境 `PermissionError: [Errno 1] Operation not permitted` 未通过；再次只跑其余 59 项全部通过。包含首帧约束、预算、原生评分隔离、privileged 开关与数据边界、下降路径的隐藏字段对照。
- `node --test tests/web/*.cjs`：17/17 通过。未调用在线模型、未真实执行有网络接口的 CPU tabletop 会话、未运行 GPU 环境或真机。不能将测试当作无泄漏全面证明。

## 对 Wiki 的映射

- [Roz](../../wiki/entities/paper-roz.md)
