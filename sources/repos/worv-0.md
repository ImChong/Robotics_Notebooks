# WoRV-0 官方推理与评测仓库

- **项目：** [WoRV-0](https://worv-ai.github.io/worv-0/)
- **源码固定提交：** [469e6be1f089e98f646222cebb95abcc3bc0ad90](https://github.com/worv-ai/WoRV-0/tree/469e6be1f089e98f646222cebb95abcc3bc0ad90)
- **发布日期：** 2026-12-30
- **代码许可：** Apache-2.0（LICENSE）；两个权重 CC BY-NC 4.0。
- **实际发布：** README、pyproject、RoboMME 推理、AK4 文本解析、执行器、模板、批量评测与汇总脚本。训练数据引擎或完整训练源码未在该提交树中确认；论文称可获得数据，具体数据下载入口未确认。LIBERO / Mind2Act 对应完整评测实现也未确认。
- **权重：** 官方 HF API 2026-12-31 HTTP 200： [WoRV-0-9B](https://huggingface.co/worv-ai/WoRV-0-9B/tree/64bd02fd19d4617887668400d01d4e2da42296fc) 四个模型分片及 MTP safetensors；[Base](https://huggingface.co/worv-ai/WoRV-0-9B-Base/tree/b5f1980d7dde46e1fc50fd4d1c84cb8d9f0553e6) 四个分片。README 称每个约18 GB BF16；未下载权重或运行推理。
- **核读范围：** README、pyproject、LICENSE，eval_robomme.sh、server.py、episode.py、drive.py、ak4.py、prompt.py、stream.py、执行器主要入口与时间律接口。核对官方项目页与 HF API。
- **通读：** 已完成

## 官方入口与运行边界

- Python 3.11–3.12；uv sync 固定 vLLM 0.34.0、vla-eval 0.9.0、toppra 0.6.11。GPU 推理和 Docker RoboMME 仿真为独立服务。使用 80GB H100/H200 的报告不意味着 8GB GPU 能运行。
- `scripts/eval_robomme.sh` 每 GPU 启动一个 `python -m worv0.robomme.server`；默认每服务器32 CPU仿真实例，通过统一 episode 队列分配分片，最后用 aggregate_results.py 归档结果。RoboMME 的模型服务默认一 GPU、131072 token 上限、224px、900输出 token/turn、greedy、MTP 关闭；与 README 通用 278192 token/3 draft 配置区分。
- `WoRV0Server.run/step` 按20 Hz 接收状态；`episode.start` 将示范每两控制步抽帧，watch turn 记录 see/memory；到 row 边界且 `Drive.due()` 才调用 `episode.prompt_at` → `stream_text` → vLLM `generate`。 `episode.ak4_act` 抽取 act，调用 `ak4.parse/check_next`；`Drive.begin` → `Executor.begin`；不可解析命令保持并记录拒绝。每次 `ak4_command` → `Drive.step` → `Executor.step` 依据测量关节输出七关节目标，普通 Panda 增加符号夹爪命令（stick 无夹爪）。
- `Executor.due` 在最少一 row（0.1 s）且到截止或事件时为真；`continue` 保留已有 phase 并可追加。注意 RoboMMEPanda 的 executor_id 明确 scene_collision、link_self_collision、sync_group 不在该评测实现中，非真机安全认证。
- README 作者重复评测九次（8 H100、每卡32仿真），报告 6669/7200=92.62%，每次 739–745/800；131072 context 溢出作为错误失败，不等于论文 745/800 的严格单次复现。此处仅核对报告。
- **本次本地检查：** 从官方固定 blob 提取 8 个 Python 模块进行 AST 解析；直接在内存加载官方 ak4.py，通过 8 项解析/截止步断言（cm→m、hold、continue、非法 next=0、整 row 与上限）；未运行 vLLM、Docker、MuJoCo 或机器人。只读环境未写本地副本。

## 原文与项目映射

- [论文](../papers/worv_0_arxiv_2612_47164.md)
- [详情页](../../wiki/entities/paper-worv-0.md)
