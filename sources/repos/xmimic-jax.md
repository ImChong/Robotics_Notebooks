# XMimic / JAX 世界模型动作跟踪训练器

- **链接：** <https://github.com/nico-bohlinger/xmimic>
- **版本：** `571715f02c51654dca07b5dfa6651d0e586ca93e`，2026-11-07
- **类型：** repo
- **论文：** <https://github.com/nico-bohlinger/papers/blob/main/2026_xmimic.pdf>
- **源码状态：** 已开源；训练、评测、CPU 回放、数据下载与评测 CSV 可获取。
- **许可证：** MIT；LAFAN1 数据及衍生物 CC BY-NC-ND 4.0，非商业。
- **核对范围：** README 全文、train.py、single_gpu.py、multi_gpu.py（含 AWLP 的 _run_awl、Prober）、algorithm.py 采集与世界模型更新、fast.py 策略/世界模型更新、evaluate.py、results/README.md 与 make_figures.py 统计规则；未运行训练。
- **通读：** 已完成
- **沉淀到 wiki：** [XMimic](../../wiki/entities/paper-xmimic-jax.md)

## 入口与证据

`python train.py --layout AWLP --log_dir runs/awlp` → `multi_gpu.run` → `_run_awl`，异步 actor 线程、WM/critic 与策略程序交换上一轮结果，独立 Prober 回传失败分布。默认单卡走 `single_gpu.run`。`python -m xmimic.evaluate runs/awlp` 加载 NPZ checkpoint 并输出 CSV；`tools/make_figures.py` 聚合 results/runs.csv 列出的逐运行结果。

当前 README 主表仅直接比较 BlinkMimic、InstantTrack v1.3、XMimic。四卡 3.5× 是墙钟对比，单卡约 1.29×；首次编译 2–3 分钟不计入训练时钟。[论文归档](../papers/xmimic-jax.md)。与 Open-X-Humanoid/xMimic 无关。

## 2026-12-29 v6 开源更新

- 固定源码 [63858b80f0a8e9a988a6a5afd7a9fd75ddf196bb](https://github.com/nico-bohlinger/xmimic/tree/63858b80f0a8e9a988a6a5afd7a9fd75ddf196bb)；[BONES.md](https://github.com/nico-bohlinger/xmimic/blob/63858b80f0a8e9a988a6a5afd7a9fd75ddf196bb/BONES.md)、docs/details.md、TRIED.md（786 个唯一 ID，L28/L32/R94/I77/N40等及未尝试、记录缺口）、run_best.sh、train.py、single_gpu.py、multi_gpu.py、time_bones.py、eval_bones.py、author_mask.py、mimicnow_actor.py。全部 134 个 Python AST 通过；16 个 CPU clock/author_mask/audit 单测通过，score 缺 torch；workflow 两项跳过。未执行 GPU 或仿真。
- 训练 launcher 验证选择 mask、帧数及缓存哈希；bones1 1150轮、bones4 1800轮；计时工具从子进程启动至 checkpoint fsync，测量暖缓存。最终 Newton 评估与转换在计时后，约10min；数据23.5GB、准备约6min、所需盘100GB。源码开源 MIT，数据许可单独；未见最终 BONES 权重或完整逐样本日志。作者 TRIED.md 多数单运行，早期原日志存在缺口。
- [联合论文与最新结果](../../wiki/entities/paper-xmimic-xsoma-2611-20452.md)
