# CMU 11-768 Assignment 2 · 数据可视化智能体评测

- **类型：** 课程作业与公开起步仓库
- **机构：** 卡内基梅隆大学（Carnegie Mellon University）
- **课程主页：** https://www.cmu-agents.com/
- **代码：** https://github.com/cmu-agents/assignment-2
- **固定版本：** [f609e76d2efd302b4b8babee06c5592899010b8b](https://github.com/cmu-agents/assignment-2/tree/f609e76d2efd302b4b8babee06c5592899010b8b)
- **作业原文：** [ASSIGNMENT.md](https://github.com/cmu-agents/assignment-2/blob/f609e76d2efd302b4b8babee06c5592899010b8b/ASSIGNMENT.md)
- **许可证：** 截至 2026-12-26 未见 LICENSE/COPYING；公开可访问不等于获得开源许可。
- **核对范围：** 官方 README、完整 ASSIGNMENT、validator/solution.py、prediction.py、baseline.py、workflow/evaluate.py、harbor_rewards.py、Harbor 示例 README/task.toml/tests/test_state.py；未调用模型、未运行 Docker 评测。
- **通读：** 已完成

## 原文与实现摘记（自主总结）

评估轨迹而非只评最终图片。四个错误族分别为 execution_failure、wrong_data、wrong_chart、hard_to_read；人类标签为终止失败才将其他三类从该样本的分母中移除。评分器验证 ID 唯一且预测与标注集合完全匹配，按四类宏平均 MCC，分母为零时返回 0 并提示支持不足。固定验证 VLM Qwen3-VL-30B-A3B-Instruct-FP8；baseline 将四类分别询问、执行失败先短路；文本过长重试及缩图代码可能削弱可读性判定。

Harbor 示例使用虚构的 20 行账目；四组结果为 558 / 420 / 1230 / 816 kg。S1 基本文件与输入摘要，S2 重新运行绘图脚本并检查 artist tree，S3 核对交付图与重绘结果（哈希和像素差比例），S4 输入微扰重新验证（420→480），S5 sidecar 与真实图交叉核查。作者示例报告错误数据、伪图与硬编码 mutant 被拒绝（0），字太小的正确数据图获 1；不是本次实测。空提交 NOP 应失败，正确 oracle 应通过；模型评分器与过程约束补足可执行测试的边界。共享容器验证不构成形式化安全隔离。

## Wiki 映射

- [作业实体](../../wiki/entities/cmu-11768-assignment-2-evaluation.md)
- [课程归档](../courses/cmu-11768-ai-agents.md)
