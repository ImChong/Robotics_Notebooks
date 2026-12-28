# GroundedRUA-BEHAVIOR-300 公开仿真数据

- **地址：** https://huggingface.co/datasets/liyuanshuai/GroundedRUA-BEHAVIOR-300
- **论文：** https://arxiv.org/abs/2612.41331
- **核对范围：** 2026-12-28 下载并全文阅读官方数据卡。
- **内容：** 300首轮模拟 episode（100任务×实例301/306/308），GPT-6.2-Sol Max、seed0；episode parquet包含success/Q、max_steps/native_steps、model/code source_commit，视频校验值；interaction parquet含按sequence组织的 tool arguments、feedback、preceding/post arm state JSON。dry_run不推进物理步；61,790物理动作、3,072,356模拟步。672×448、30模拟fps、三视角视频（不是每秒执行30次VLM推理），frame_before/after除以30得视频时间。SHA256SUMS 可核对数据与视频。
- **边界：** 212/300成功、mean Q=.809；301-T24由评测团队末帧确认，其余299来自仿真器；不含Pass@2独立重试、完整模型对话、原始RGB-D、内部提示词、中间视觉查询、私有仿真状态或真实机器人记录。数据卡未声明许可，不应把公开下载等同商业使用许可。
- **关联：** [论文](../papers/groundedrua-arxiv-2612-41331.md) · [实体](../../wiki/entities/paper-groundedrua.md)

## 实际 parquet 复算

Hub revision f8953817e0270f9307c956620be4b43e3a2e2215，非 gated、public；文件目录307项，300视频、4 parquet、card/attributes/SHA256SUMS。实际下载 episodes.parquet（32,239 bytes，SHA256 be15d820d88ea74ffc48a9855680f2d06c2b8abd56168c07d93ef934c564733d），用 pyarrow 读取并聚合：300行，success=212，Q 均值0.8088048664298665，实例301/306/308成功72/69/71；actions 61,790、previews 78,185、native_steps 3,072,356。source_commit 共三个（201条0e326992、96条dbdc8266、3条8d522b1a），并非同一源码版本的证明；源码均未公开。未下载全量 interactions 和视频，复算只验证发布 episode 汇总的内部一致性，并非独立运行。
