# wangyenjen/MimicNow 官方实现

- **类型：** repo
- **链接：** <https://github.com/wangyenjen/MimicNow>
- **版本：** [07f72f375320cd3a3b7ab6db8d93742403cd8150](https://github.com/wangyenjen/MimicNow/tree/07f72f375320cd3a3b7ab6db8d93742403cd8150)
- **论文：** <https://mimicnow.github.io/mimicnow-paper.pdf>
- **项目：** <https://mimicnow.github.io/>
- **权重：** <https://github.com/wangyenjen/MimicNow/blob/07f72f375320cd3a3b7ab6db8d93742403cd8150/checkpoints/mimicnow_seed0.pt>
- **许可证：** Apache-2.0（代码）；G1 机器人描述 BSD-3-Clause；BONES-SEED 数据独立协议、需授权访问。
- **核对日期：** 2026-12-24
- **核对范围：** 固定提交树、README、tools/README、配置 YAML、scripts/train.py/warm_cache.py/evaluate.py、tools 数据制备入口、核心训练/世界模型/策略更新/回放/物理 reset/镜像/接触间隙/筛查与评测代码；checkpoint 与模型资产文件存在性核对，未加载二进制参数或下载门控数据。
- **通读：** 已完成

## 真实运行路径

| 环节 | 公开入口与实际代码 |
|---|---|
| 环境 | `tools/setup_env.sh` 固定 Isaac Lab 到 `46d6cc3d7b115906fad12efd372fbf69f4e3d3ed`，Python 3.12、CUDA 13 驱动及 C 编译器；依赖版本锁定。 |
| 数据 | `tools/download_bones_seed.py` 锁定 `bones-studio/seed` revision `2f59b2077b9da34dd4e43618e705c7cb962c9a66`，校验 23.5 GB G1 archive hash；`prepare_bones_seed.py` 从 120 Hz、cm/deg 转 SI 与 50 Hz、76-D float32 帧，写 `states.npy` / `library.json`；`prepare_curricula.py` 按 metadata package/category/content_name 生成绑定顺序的 taxonomy。 |
| 预热 | `scripts/warm_cache.py` 默认 420 s 丢弃式训练，仅保留编译缓存，冷启动约多消耗 3 min；README 估计单机一次约 8 min，报告实验均预热。 |
| 训练 | `scripts/train.py` process clock 早于大模块导入，解析 YAML→`mimicnow/train.py`；`CompactMotionLib` / `TrackingSim` → `Collector.collect`、`ReplayBuffer` → `WorldModelLearner.update` 8 步窗；250 次仅 WM 后用 `ActorCriticLearner.update` / `ActorGraph` 冻结世界模型、32 步反传，另拟合 twin critic。 |
| 课程 | `world_model_exam` → `wm_screen.screen_clips` 对 live policy 副本预测，`FailureSegmentReset` 维护候选池及物理失败计数，`masked_reset` 从真实仿真续接状态或参考重置。 |
| 几何 | `LegClearance` / `Admissibility` 加权软惩罚，冻结 LegGapNet、BodyGapNet 在 actor 的 imagined reward 中扣除；`start_state.LegSeparator` 仅修正初始仿真腿部位置，参考保持不变。 |
| 保存与评测 | `final.pt` 是 EMA actor，另存 `final_live.pt`；`--evaluate` 在训练子进程退出后另启 `scripts/evaluate.py`（默认 4096 环境流式调度），实例化 Policy / MotionLib，确定性 fp32 物理仿真逐片段到末尾或触发阈值，输出归一化回报、失败名、逐片段误差、checkpoint SHA256 等 JSON。 |

## 可复现范围

- 已发布训练/评测脚本、YAML、G1 USD/MJCF 资产、预拟合 gap 网络、seed 0 checkpoint；`tools/fit_leg_gap.py` / `fit_body_gaps.py` 可重拟合几何网络，MJCF→USD 转换过程未打包，未见独立 G1 真机部署脚本。
- 默认准备 **142,220** 条（镜像包含），论文 **129,514** 条精确清单未提供。可用 `--clip-list` / `--limit` 生成自有子集，重建 taxonomy；不能将默认整库数视为原论文分母。
- 900 s 指已预热 cache 的进程启动到保存策略，包含本轮初始化及编译；评估单独 ~5 min；一次性几何拟合与数据下载/准备不在 900 s 内。RTX 5090 数值不能外推 RTX 3070。
- 代码核查时 50 个 Python 文件通过 AST 解析、setup shell 通过 `bash -n`；train、warm_cache、download、prepare CLI 的 `--help` 正常；合成两镜像片段测试确认 taxonomy family 同组。当前未安装 torch / Isaac Lab，未训练、未运行真实仿真评测或真机闭环。
- 论文口径：[全文归档](../papers/mimicnow-2026.md)；[项目页归档](../sites/mimicnow-project.md)。
