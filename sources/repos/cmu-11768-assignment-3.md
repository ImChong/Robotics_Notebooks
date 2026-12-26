# CMU 11-768 Assignment 3 · ScottyRL 智能体强化学习

- **类型：** 课程作业与公开起步仓库
- **机构：** 卡内基梅隆大学（Carnegie Mellon University）
- **课程主页：** https://www.cmu-agents.com/
- **代码：** https://github.com/cmu-agents/assignment-3
- **固定版本：** [88d1b1fa2aea58938d6d251847ce5559c4ac6558](https://github.com/cmu-agents/assignment-3/tree/88d1b1fa2aea58938d6d251847ce5559c4ac6558)
- **作业原文：** [ASSIGNMENT.md](https://github.com/cmu-agents/assignment-3/blob/88d1b1fa2aea58938d6d251847ce5559c4ac6558/ASSIGNMENT.md)
- **许可证：** 截至 2026-12-26 未见 LICENSE/COPYING；公开可访问不等于获得开源许可。
- **核对范围：** 官方 README、完整 ASSIGNMENT；六个学生实现文件 advantages/datagen/train/common/train/sync/train/async_grpo/tinker_adapter；types、rollout、xml_tool_call、number_search、textcraft/env；七份实验 YAML 与 required_runs、测试接口名。未运行付费训练、未导出模型，不声称已完成训练代码。
- **通读：** 已完成

## 原文与实现摘记（自主总结）

- Qwen3.5-4B，LoRA rank 32；Number Search 50,000/1,000 任务，TextCraft-Synth 852 train / 213 medium / 136 hard；前者严格二分预算，后者要求按配方实际生产且调用 finish 判终态。
- 轨迹 token 原样保存；只有模型生成的 token 计损失。长度 n token 的 targets 长 n−1，位置 j 对应 tokens[j+1]；模板改写时切断拼接。GRPO 使用回报减组均值（不除组标准差），相同回报组不更新；按整个 batch 的 action-token 总数归一化，不是照搬固定生成预算常数。
- 同步更新后再采样；异步 worker 捕获 policy/version 一致快照，队列有界，消费时按 version 差拒绝陈旧组、独立 eval 快照、失败及时取消等待。Tinker 0.24.0 API；submit_update 为学生 TODO，要求先提交 forward/backward 与 optimizer 请求再等待结果。
- 七个必做实验（教学配置，不代表实测结果）：同步 REINFORCE G1、GRPO G8、异步 G8/stale2、G2、stale4+IW 与 no-IW、TextCraft G8×16 groups/32 workers/queue16/stale4。各 50 learner iterations；模型版本只在实际优化步增加。评测每 10 iterations、50 任务各 4 rollout。
- 日志分离 rollout/optimizer/eval，诊断 IW/degenerate/entropy/grad norm；完整优化状态与 sampler weights 不是同一 checkpoint。作业估算 Number Search 单次 ~$10/40min，TextCraft ~$100/6–8h（非当前价格）；不含实测。

## Wiki 映射

- [作业实体](../../wiki/entities/cmu-11768-assignment-3-scottyrl.md)
- [课程归档](../courses/cmu-11768-ai-agents.md)
