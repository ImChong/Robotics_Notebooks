# 单卡 A800 的 LingBot-VLA 2.0 后训练工程记录

- **原文与代码：** [liuforge/lingbot-robotwin-posttrain](https://github.com/liuforge/lingbot-robotwin-posttrain) · [固定 revision](https://github.com/liuforge/lingbot-robotwin-posttrain/tree/5ee71cc09ad92f7d19f71ac6eaf517043e35f4a1)
- **作者/许可：** Junyan Liu（LICENSE，MIT；上游模型、数据不适用此仓许可）
- **核查日期：** 2026-12-29；Git HEAD `5ee71cc09ad92f7d19f71ac6eaf517043e35f4a1`；codeload tar.gz SHA256 `787a8361ed3d5682c65ac7e60fbca07c812153bd98bb7da43a6e5c60bd2b715c`，145937 bytes，107 文件（58 Python、20 YAML、24 个测试文件）。
- **核对范围：** 完整 README、LICENSE、接口说明、列查询补丁、profiling 和配对更新探针、FP32 runtime、优化器 CPU staging、严格恢复、full-pass、cgroup guard、任务/训练计划与关键配置、padding/column 测试、公开 facade 与训练入口。全仓文件清单、58 个 Python AST、20 个 YAML 解析。未逐行阅读所有辅助/历史 bootstrap 脚本和所有测试；未运行 GPU trainer、真实 DCP/真实 Muon replay 或仿真。README 描述的实验原始 JSONL、日志、视频、权重及 norm 文件不在该 commit；只有脚本、配置、任务列表及计划中的验收摘要，不能独立复跑训练。
- **通读：** 已完成
- **上游：** [Robbyant/LingBot-VLA 2.0](https://github.com/Robbyant/lingbot-vla-v2) · [RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin)，这是独立使用者工程记录，不是 Robbyant 发布新模型。

## 条件与诊断边界

README：A800 80GB，Aloha-AgileX 50 任务 × 50 clean 示范，LeRobot ~55 万帧；预测窗口 50，flow matching L1，visual-alignment 教师冻结，Muon+AdamW fallback。训练 68,723 步第一阶段、41 低成功任务 29,065 步第二阶段。固定配置实际第一阶段 global batch 8、micro4×accum2、lr峰值5e-5、max68723；第二阶段 global16、micro8×accum2、lr峰值1e-5、min1e-6、warmup3%、workers0。README 表格的 batch16/lr1e-5 不代表每个阶段。Stage3 计划记录 549787 全量帧、465044 priority 帧、84743 replay 帧；后两阶段“全遍历”必须用 committed coverage 验证，不能只乘训练步数。

| 问题 | 原始作者结果/条件 | 源码核查 |
|---|---|---|
| 图像冗余解码 | 24.04 s/step、GPU 5.67 s；CPU profiler 16 样本内 _query_hf_dataset 22.31 s、2736 次图像解码 | `lerobot_column_query.patch` 先 select_columns 后 relative indices；`profile_vla_pipeline.py` 固定 sampler indices、逐字段 tensor equality 与不开 profiler 的重复计时。输入 23.80→1.55s（15.35×）；作者整步约7.04s（3.41×），不是网络前向提速。64MiB shm 对90MiB batch，只能 workers0；file_system sharing 仍需 POSIX shm。 |
| 归一化错配 | YAML clean50，实际训练 robotwin.json；推理按 clean50 | 历史 checkpoint 必须用实际训练统计，后训练 runtime 强制 robotwin.json；hash 文件和兼容性，不单纯改两个 YAML。单例400步失败→58步成功；10任务20回合 18.5→20.0%，196 对 McNemar p≈0.26，不支持显著改善。 |
| 末尾 padding | 50 步窗口尾部补齐被算进 loss | `test_padding_mask.py` 断言时间 mask 与关节 mask：部分 padding loss 1.75、无 padding loss4、全 pad finite0；测试依赖修改后的上游 policy，仓内没有 policy 实现。 |
| BF16 保存主权重 | 20 真实更新诊断（micro1×accum16），另取实际第一步梯度/momentum CPU 配对 | `probe_effective_updates.py` 抓五参数族小矩阵，3D MoE 选完整活跃 expert，4M 元素总抓取预算；replay_actual_step 仅首步真实梯度及 momentum；update 监控用抽样平铺索引，并不估计全模型。 |
| FP32 续训 | 单卡短验收 20 更新/80 microbatch loss finite，恢复20→40，HF export 1708 tensor key/shape；正式续训曾在1332步因 cgroup 门槛停；修正后闭环未测 | `fp32_training_runtime.py` 进程内包装上游 trainer、FSDP2 world=1 mixed precision、FP32 主权重/梯度/规约，BF16 compute；`OptimizerStateOffload` 不卸载参数/梯度，按上游原始 shape groups 和 megabatch 最大组保留数值布局，分组 staging CPU FP32 momentum/Adam moments、仍调用原优化器。源码不替代上游。 |

BF16→FP32 非零更新率（作者代表矩阵首步 CPU replay）：VLM 0.519→99.932%；expert 0.203→99.848%；state proj 0.045→25.384%（填充无梯度）；action 0.033→99.775%；alignment 0.0024→99.957%。两臂同时改变权重和 momentum dtype；CPU/GPU Newton–Schulz 数值可能不同，不能把差值全部归于单变量。正式 FP32 stage3 计划：micro4×accum4，549787 unique +5 tail repeats=549792 receipts，34362 update；stage3 config `enable_mixed_precision: true` / `enable_fp32: false` 配合 world-one FSDP2 运行时明确检查 persistent FP32、param_dtype BF16、reduce_dtype FP32。flags 名称不能孤立解读。估算参数+梯度各23.75GiB，CPU moments 25.22GiB，整模型 BF16 copy 上界11.88GiB；估算不含 teacher/activations/restore peaks。无 world-one 分片容量收益。

`StrictCPUCheckpointer` 读 DCP 文件 metadata，CPU unflattened FQN state，禁止 partial load，严格验 shape/finite/组参数顺序与元素个数，明确保留源29065及本轮 checkpoint 区别。预取不等于覆盖：`FullPassSchedule` 无放回洗牌并补最少重复，`CoverageTracker` 在真实 optimizer.step 后提交；loader generator 专用，恢复匹配 scheduler/data/RNG。Staging checkpoint 写全后同目录 rename，并 quarantine 未完整旧目录；HF tensor inventory 校验，不覆盖已完成源。Cgroup clean-file 估计扣掉 shmem/dirty/writeback/unevictable 后才从 current 减去，仍不是保证可回收。训练进程硬预算通过 mem_get_info 和 fraction0.9（vGPU 属性报告0）。同一 GPU batch16 16.3 s→batch8 13.5s，吞吐反从0.98→0.59样本/s。

## 作者评测

阶段1 clean 572/5000=11.44%；阶段2 clean601/5000=12.02%，randomized556/5000=11.12%。9强任务60.56→61.00%；41弱任务0.66→1.27%。最终 clean/random 各 50×100，合计10000，不含第一阶段5000；第一/第二轮 FP32/BF16 推理及归一化条件不同，+0.58pp 不可归因于定向训练。修复精度后的闭环结果未公布。配对比较必须一致 task/scene seed/instruction/policy seed/initial state+image SHA256，200 次各组不等于200对，修复身份缺口后再比较。Stage3 计划 readiness 项为作者记录，不是公共原始日志或新的闭环成绩；正式阶段尚未完成。

## 运行入口及独立轻量测试

公开 `scripts/project/lingbotvla.sh` facade 分发准备/转换/统计/检查及 smoke；`run_clean_visual_align.sh` 调用上游 torchrun/trainer；`fp32_training_runtime.py --config ... --mode smoke|benchmark|train` 适配上游 `tasks/vla/train_lingbotvla.py`，启动前核查源 DCP/模型/统计/训练数据、恢复检查点路径、GPU 与 cgroup 预算。完整 repo 本身缺失 upstream trainer、norm stats、全量 manifest `competition_clean.txt`、checkpoint、原模型与数据；路径硬编码 /mnt/proj/LingBotVLA，SwanLab 需自备凭据，不能单独运行。具体版本需依赖外部工程代码/补丁/数据，部分修复仅由测试描述。

独立验证（无 GPU）：固定归档 58/58 Python AST、20/20 YAML safe_load；直接加载原 stdlib helper，合成 19 帧 batch8 验无放回+5尾补齐、提交前不计/rollback、恢复 cursor、全部覆盖；cgroup 合成110GiB current/70GiB clean→40GiB noncache，OOM event 拒绝；McNemar 合成 gains2 regressions8 p=0.109375。NumPy 按 round-to-nearest-even 模拟持久 BF16 1.0 每次减1e-5共100次仍1.0，FP32 master逐次0.99899864；只是标量数值例证，不是 Muon、DCP 或实际矩阵复现。

映射：[单卡 LingBot 后训练工程](../../wiki/entities/lingbot-robotwin-posttrain.md)。
