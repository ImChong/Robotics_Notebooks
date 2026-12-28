# AmphionLive：An Open-Source Full-Duplex Voice Interaction Agent

- **原文：** [arXiv:2612.13684v1](https://arxiv.org/abs/2612.13684v1)；[PDF](https://arxiv.org/pdf/2612.13684v1)。
- **机构：** Amphion Technology、香港中文大学（深圳）。
- **核对范围：** v1 共 42 页，§1–7、表 1–16、图 1–15、附录 A–J（含数据合成提示、声学分布、委派与识别误差、训练动态）。核对官方 README、架构概览、模型运行与 Fast-RUA 示例、公开 HF 元数据及 9B/数据卡，未测试 GPU 或真实设备。
- **通读：** 已完成
- **代码：** [固定提交 d285bb1](https://github.com/AmphionTeam/AmphionLive/tree/d285bb1bf9b6ed7f1899dd7eaba28c4b0c589a0c)，Apache-2.0；上游组件各有许可。
- **模型：** [9B](https://huggingface.co/AmphionLive/AmphionLive-1.0-9B/tree/16d183e7e8d4d45f6e35b52343efc8d55fc02f2d)、[4B](https://huggingface.co/AmphionLive/AmphionLive-1.0-4B/tree/5fc370e99a6cec1a69800f2159b5104b9fb4f3d6)、[1.7B](https://huggingface.co/AmphionLive/AmphionLive-1.0-1.7B/tree/204d590760e0c1647d37494fb8f881db643be48d)、[0.6B](https://huggingface.co/AmphionLive/AmphionLive-1.0-0.6B/tree/f0784848138923a679e69e060daf8c04f160c51f)、[Talker](https://huggingface.co/AmphionLive/AmphionLive-1.0-Talker/tree/b7f7b77eeeef144090e1f2af59a219a538d3e6e2) 均非 gated，模型卡 Apache-2.0。
- **数据：** [EmiliaDuplex 固定版本](https://huggingface.co/datasets/AmphionLive/EmiliaDuplex/tree/ac3e8aa9ee7166fe6e4cf2bd82290da23481e8fe)，非 gated、Apache-2.0，API 显示 32,069 文件、约 4.14 TB 存储（含过滤分区）。未下载数据主体。发布卡列 2,869,488 行 / 32,029 Parquet 分片（包含 filtered_out、validation 和增广）；原论文 2.42M 是基础会话。训练 Thinker 不消费助理声道，仅以其对齐时序；发布版 9B BF16 合并 LoRA，独立可下载未合并适配器。

## 核读结论

- 55.8k 合成小时仅 46.5k 用于训练，约 83.33%；1.44M 委派/工具与 981k QA 会话；十语言不是十语言真实评测，主要中英。
- 表 2–3：80 ms 帧时钟、1.00 s 实际首词、0.99 s 打断停止；真实停顿与背景讲话仍是弱点。表 9：让话头从纯隐状态 0/32 TEXT、2/32 PAD，到带 direct audio 与 dropout/null 的 25/32、28/32。
- 附录 H：非盲 LLM 判断 33/63 汇报合格，不是完整任务成功率。表 5 与表 6 测试规模与分母不同。
- 示例代码宣称 20 Hz LIBERO-PRO 的检测到制动与声学端到端延迟必须分开。CPU 原仓独立 bridge 测试 5/5 通过；43 个主要 Python 文件 AST 解析成功。未执行语音模型或真实机械臂。本页只归纳事实，不转载全文。

[独立节点](../../wiki/entities/paper-amphionlive.md)
