# RoboUniverse-10K 官方评测实现

- **类型：** repo
- **链接：** https://github.com/Einsia/RoboUniverse-10K
- **论文：** https://arxiv.org/abs/2611.31002
- **项目主页：** https://lab.einsia.ai/robo-universe/
- **数据：** https://huggingface.co/datasets/Einsia/RoboUniverse-10K
- **许可证：** Apache-2.0（代码）
- **评测代码提交：** [532745c834b3f1d3e798d7a9646f9742a24ce95e](https://github.com/Einsia/RoboUniverse-10K/tree/532745c834b3f1d3e798d7a9646f9742a24ce95e)
- **核对日期：** 2026-12-02
- **核对范围：** 在此前 README 与 evaluate.py 核对基础上，复核发布版的 README、inference.py 与 summarize.py；实际运行清单读取和 CLI 帮助，未启动 Isaac Sim / Harbor 或模型服务。

## 复现入口

- `evaluate.py list --data "$DATA" --split heldout500`：读取 catalog.csv 与 splits/heldout500.csv。
- `evaluate.py prepare`：materialize 校验 ZIP 和依赖哈希、解包、生成隔离凭据、配置 Docker Compose。
- `evaluate.py run`：显式接受 Isaac Sim EULA、指定新工作目录、case 或 split；subprocess 调用 Harbor，独立 verifier 给出结果；summarize.outcome 区分成功、失败和基础设施异常。
- 该提交的 README 以 SHA-256 固定数据目录及留出清单；实测 [数据 revision 0775b4832b70997eb9b138072566cff5d13b254a](https://huggingface.co/datasets/Einsia/RoboUniverse-10K/tree/0775b4832b70997eb9b138072566cff5d13b254a) 的两个 CSV 均与其匹配，10,807 项目录中可选出 500 条唯一留出任务（200 单臂、300 双臂）。
- [模型 revision c62098b3c2b7dc53648ecb1072f5af85083348ef](https://huggingface.co/Einsia/RoboUniverse-35B-A3B/tree/c62098b3c2b7dc53648ecb1072f5af85083348ef) 的模型卡声明 Apache-2.0；模型 API 元数据列出 16 个 safetensors 权重分片、非 gated，未下载分片。项目 README 使用 SGLang 0.5.21，评测端 Python 3.12、Harbor 0.25.0、Docker Compose 与 Isaac Sim 5.1。
- `inference.py run` 验证模型服务、准备选中任务，再用 Claude Code 2.1.283 运行 Harbor（关闭 thinking）；`summarize.py` 按 manifest 保留缺失、歧义和异常，输出的 scored 成功率不以全部预定任务作分母。
- 数据卡未标统一许可证；[THIRD_PARTY.md](https://huggingface.co/datasets/Einsia/RoboUniverse-10K/blob/0775b4832b70997eb9b138072566cff5d13b254a/THIRD_PARTY.md) 明确保留 Isaac、AgileX Piper、Poly Haven、RoboDojo 等上游条款。

公开内容是评测实现与环境包，不应据此声称完整 Real2Sim builder 或训练脚本已公开。

- [论文归档](../papers/robouniverse_10k_arxiv_2611_31002.md)
- [项目页归档](../sites/robouniverse-10k.md)
- [知识实体](../../wiki/entities/paper-robouniverse-10k.md)
