# BehR-WM 作者源码归档

- **类型：** 代码仓库
- **代码：** https://github.com/Ricardo-H/behr-wm
- **固定版本：** [83ca18c4049993025a6da786e258982b268774e4](https://github.com/Ricardo-H/behr-wm/tree/83ca18c4049993025a6da786e258982b268774e4)
- **论文：** https://arxiv.org/abs/2604.13824v2
- **协议：** 仓库 Apache-2.0；权重模型卡注明继承底座许可，上游环境和评测数据各自适用原条款。
- **核对范围：** README、安装/评测指南、数据版本说明、WM 交互、W2R 回放、配对聚合和 Metric 3 概率评分入口。
- **通读：** 已完成

## 资源与入口

- [评测说明](https://github.com/Ricardo-H/behr-wm/blob/83ca18c4049993025a6da786e258982b268774e4/docs/EVALUATION.md)：vLLM 服务、单步 EM、任务回放和独立 Metric 3；不含 GRPO 训练入口。
- [上游评测数据](https://huggingface.co/datasets/X1AOX1A/LLMasWorldModels/tree/ff6ae2b924d1a49e4b89825913887f2ea96cb282)：作者下载器固定的 revision。不是新增的 BehR 预处理训练集。
- WebShop：[Qwen2.5-7B](https://huggingface.co/Ricardo-H/BehR-WorldModel-Webshop-Qwen2.5-7B)、[Llama3.1-8B](https://huggingface.co/Ricardo-H/BehR-WorldModel-Webshop-Llama3.1-8B)。
- TextWorld：[Qwen2.5-7B](https://huggingface.co/Ricardo-H/BehR-WorldModel-Textworld-Qwen2.5-7B)、[Llama3.1-8B](https://huggingface.co/Ricardo-H/BehR-WorldModel-Textworld-Llama3.1-8B)。

| 入口 | 所核对的实现 |
|---|---|
| `eval/02_task_success_rate/run_wm.sh` | 调用 `interact_with_wm.py`，保存逐任务 JSON |
| `eval/02_task_success_rate/run_wm2real.sh` | 启动后端，`cal_wm2real.py` 按原任务索引顺序执行日志动作，不让智能体重新决策 |
| `eval/02_task_success_rate/analyze_pairwise_cr.py` | 对共同任务 ID 建成功列联表；需检查两个输入有无缺失任务 |
| `eval/03_behavior_consistency/behavior_metric.py` | 请求参考服务返回已给定动作的 token 对数概率；公开的独立评分，不是训练集成 |

[独立详情](../../wiki/entities/paper-behr-text-world-models.md) · [论文归档](../papers/behr-text-world-models.md)
