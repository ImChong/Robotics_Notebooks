# RUHL 官方代码仓库归档（xwzhang221/RUHL）

- **类型：** repo
- **仓库：** <https://github.com/xwzhang221/RUHL>
- **项目页：** <https://xwzhang221.github.io/RUHL/>
- **固定版本：** `ec38d04bb5511ff43bd4b3a071b4c8588ea43e71`（`Initial commit`，创建 `2026-12-30T10:34:48Z`，最近推送 `2026-12-31T02:46:00Z`）
- **许可证：** MIT License（根 `LICENSE`，Copyright (c) 2026 Xingwu Zhang）
- **依赖：** `numpy>=1.26`、`opencv-python-headless>=4.9`、`scipy>=1.11`、`pytest>=8.0`、`ruff>=0.6`（`requirements.txt`）
- **核查日期：** 2026-12-31
- **核对范围：** 浅克隆仓库至临时目录并核对 `README.md`、`LICENSE`、`requirements.txt`、`docs/architecture.md`、`docs/workflow.md`、`harness/README.md`、`harness/audit_policy.py`、`harness/gate_check.sh`、`harness/live_probe.py`、`harness/hardware_and_rules.md`、`harness/spawn_worktree.sh`、`harness/launch_template.sh`、`XPolicyLab/policy/RUHL/{deploy.py,deploy.yml,model.py,policy.py,router.py,arm.py}`、`plug_key.py:blade_direction`、`precision_skills.py:_mallet_rays` 与全部 `test_*.py` 统计。未运行 Isaac Sim / RoboDojo，未成功执行 pytest（见下方环境限制）。
- **通读：** 已完成

## 关键入口与模块结构

- `XPolicyLab/policy/RUHL/`：运行时非 `test_*` `.py` 文件共 **33 个**（`__init__.py`、`deploy.py`、`model.py`、`policy.py`、`router.py`、`arm.py`、`motion.py`、`eyes.py`、`vision.py`、`regions.py`、`language.py`、`skills.py` 及任务族模块 `articulation.py`、`assembly.py`、`board.py`、`coin.py`、`desk_sort.py`、`digits.py`、`dynamic_mem.py`、`generalization.py`、`long_horizon.py`、`memory_skills.py`、`mugs_sweep.py`、`packing.py`、`pens.py`、`planar.py`、`plug_key.py`、`pouring.py`、`precision_skills.py`、`stacking.py`、`toast.py`、`tower.py`、`vessels.py`）。
- `XPolicyLab/policy/RUHL/deploy.yml`：`policy_name: RUHL`、`protocol: ws`、`eval_batch: true`、`action_type: joint`。
- `XPolicyLab/policy/RUHL/deploy.py`：`clean(o)` 白名单仅保留三路相机（`cam_head` / `cam_left_wrist` / `cam_right_wrist`）的 `color`、`intrinsic_matrix`、`extrinsic_matrix`、`instruction` 字符串、双臂 `arm_joint_state` / `ee_pose` / `ee_joint_state`；`eval_one_episode_batch` 调用 `reset`、`update_obs_batch`、`get_action_batch` 并逐帧执行 `take_action_batch`。
- `XPolicyLab/policy/RUHL/model.py`：`Model` 按环境维护 `policy.py:Agent` 实例，`get_action_batch` 断言输入仅含 `{"vision", "state", "instruction"}`，调用 `agent.act(o)` 获取 8 步 `float32` 动作块并校验有限值。
- `XPolicyLab/policy/RUHL/policy.py` & `router.py`：协程状态机（`yield` / `yield from`）。`router._skill(text)` 与 `policy.Agent.run()` 基于自然语言指令关键词子串分派至对应任务族技能函数（如 `plug_in_charger`、`insert_key`、`press_by_number`、`make_toast`、`hang_mugs`、`sweep_blocks`、`play_board`、`play_Xylophone` 等），`yield None` 作为显式 RGB 观测屏障。
- `harness/`：
  - `audit_policy.py`：校验 `deploy.py` SHA-256 锁定值与禁用模式（`transformers`、`ultralytics`、`segment_anything`、`groundingdino`、`torch.load`、`torch.hub`、`onnxruntime`、`.safetensors`、`.pth`、`.onnx`、`from/import task`、`from/import env`、`eval_result`、`reward_manager`、`layout_id`、`distance_to_image_plane`、`approximate_depth`）。
  - `summarize_eval.py`：汇总 `_result.json` 生成低分优先失败分诊表。
  - `spawn_worktree.sh`：为单一技能模块创建独立 `git worktree`（分支 `ruhl/<module>`）并渲染工作智能体提示词。
  - `live_probe.py`：隔离每 GPU 运行目录（`$RUHL_LIVE_ROOT/ruhl_live_g<gpu>`），调用 `audit_policy.py` 后运行仿真，仅导出公开 RGB 拼图、8 时刻三相机时间序列、关键帧、`policy.log` 与官方分数。
  - `gate_check.sh`：检查临时 `probe_*` 目录、静态审计、离线 pytest、ruff 与可选单模块文件归属。

## 本地实际核验记录

| 检查项 | 结果 | 说明 |
|---|---|---|
| `sha256sum deploy.py` | **通过** | `a2021a3b5859674c9dcafcdb116c8e7984eb327909f4b8e6e9be35c4be258f10`，与 `audit_policy.py` 中 `EXPECTED_DEPLOY_SHA256` 一致。 |
| `python3 harness/audit_policy.py --policy-dir XPolicyLab/policy/RUHL` | **通过** | `AUDIT PASS: 32 runtime modules verified \| deploy.py SHA-256=a2021a3b5859674c...`（跳过 `deploy.py` 本身，合计 33 个非测试运行时文件）。 |
| `test_*.py` AST 统计 | **差异记录** | 实际共 **39 个** `test_*.py` 文件，**523 个**顶层 `def test_*` + **166 个**类内 `def test_*` = **689 个**测试函数定义；README/项目页/workflow 文案仍写「353 offline unit tests」。 |
| `python3 -m pytest -q XPolicyLab/policy/RUHL/` | **未通过环境启动** | 本机默认 Python 环境因 `numpy 2.2.6` 与 NumPy 1.x 编译的 `cv2` 冲突，且 `anyio` 插件导入 `_pytest.scope` 报错，未能在当前容器实跑离线单测。 |

## 合规边界观察（对照 RoboDojo 2026-12-29 Agent Track 规则）

- **推理期隔离：** `deploy.py` 与 `audit_policy.py` 确认推理期无深度通道、无物体真值、无预训练权重与在线 LLM。
- **开发期与路由机制：** `docs/workflow.md`、`harness/live_probe.py` 显示开发期依据 RoboDojo 仿真 rollout 的公开 RGB 失败帧与 `_result.json` 分数反复改写模块；`router.py` 与 `policy.py` 通过指令关键词子串路由到任务族专用模块。这两点与 [RoboDojo Agent Track 2026-12-29 规则](../sites/robodojo-agent-track-rule-2026-12-29.md) 第 3 节（禁止基于 RoboDojo 布局 rollout 迭代修改策略/harness）与第 4 节（禁止按任务选择预写动作程序/工作流）不同，应与官方合规上榜条目明确区分。

## 对 wiki 的映射

- [RUHL 实体页](../../wiki/entities/ruhl.md)
- [RUHL 官方项目页归档](../sites/ruhl-project.md)
- [SourceMind 微信报道归档](../blogs/wechat_sourcemind_ruhl_2026-12-31.md)
