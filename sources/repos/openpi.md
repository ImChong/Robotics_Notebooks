# openpi（Physical Intelligence）

> 来源归档（官方代码仓）

- **标题：** openpi — Open-source models and packages for robotics
- **类型：** repo
- **链接：** https://github.com/Physical-Intelligence/openpi
- **关联论文：** [π0.5](https://arxiv.org/abs/2504.16054) · [Knowledge Insulation](https://arxiv.org/abs/2505.23705)
- **关联项目页：** <https://www.pi.website/blog/pi05>
- **入库日期：** 2026-10-03
- **一句话说明：** Physical Intelligence 官方机器人模型仓库，包含 π₀、π₀-FAST 与 π₀.₅ 的代码、训练/推理示例及公开 checkpoint。

## 开源核查（截至 2026-10-03）

- **代码：** 已公开。README 将 π₀.₅ 列为仓库支持模型；支持 flow-matching head 的训练与推理，并提供 LIBERO 微调配置和机器人推理服务入口。
- **权重：** 已公开。README 列出 π₀.₅ base checkpoint（gs://openpi-assets/checkpoints/pi05_base）及 π₀.₅-LIBERO、π₀.₅-DROID 微调 checkpoint。
- **数据与完整训练配方：** 未全部公开。README 对模型预训练规模作出说明，但本仓库没有发布组成预训练数据的完整数据集。
- **Knowledge Insulation 边界：** README 说明 π₀.₅ 权重经过 Knowledge Insulation 训练；当前公开微调代码支持 flow-matching head，但没有实现论文所述用 FAST 目标更新 VLM 骨干的 KI 微调方案。细节见 [论文来源归档](../papers/knowledge_insulation_arxiv_2505_23705.md) 及 [官方 issue #649](https://github.com/Physical-Intelligence/openpi/issues/649)。

## 主要入口

| 用途 | 仓库入口 |
|---|---|
| 通用模型与基础 checkpoint | README 的 Model Checkpoints |
| π₀.₅-LIBERO 微调 | pi05_libero 配置、scripts/train.py |
| 推理与动作块生成 | policy.infer(example)["actions"] |
| 独立策略服务 | scripts/serve_policy.py；仓库另有远程推理示例 |
| PyTorch 版本 | README 的 PyTorch Support（π₀ 与 π₀.₅，限制见官方文档） |

> checkpoint 可作为微调/推理起点；接入新机器人仍需适配观测、动作空间、归一化和执行接口。仓库示例不等于任意机器人开箱即用。

## 延伸与策展

- [Humanoid Motion Intelligence 开源项目主表](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E5%BC%80%E6%BA%90%E9%A1%B9%E7%9B%AE%E4%B8%BB%E8%A1%A8.md) 将 openpi 归入「世界模型、VLA与Agent」路线。
- [openpi-rtc.md](openpi-rtc.md) 记录社区 Real-Time Chunking 实现；官方 openpi 栈未内置 RTC 一等入口，LeRobot 文档见 [lerobot-rtc-docs.md](../sites/lerobot-rtc-docs.md)。

## 对 wiki 的映射

- [π0.5 论文实体](../../wiki/entities/paper-pi05-open-world-vla.md)
- [π₀ 论文实体](../../wiki/entities/paper-pi0.md)
- [π₀ 策略方法页](../../wiki/methods/pi0-policy.md)
- [Humanoid Motion Intelligence](../../wiki/entities/humanoid-motion-intelligence.md)
- [χ₀ / kai0](../../wiki/entities/paper-kai0.md) — 基于 openpi 的协同叠衣后训练与部署对齐
- [Jetson Thor π₀.₅ 教程](../courses/jetson_openpi_pi05_on_thor.md)
- [Knowledge Insulation 论文实体](../../wiki/entities/paper-knowledge-insulation.md)

## π₀.₅ 官方源码调用核对（2026-11-10）

- **核查版本：** GitHub `Physical-Intelligence/openpi` 的 `main` 分支（当次读取；**未锁定 commit**），查看 README、`scripts/serve_policy.py`、`src/openpi/policies/policy_config.py`、`policy.py`、`src/openpi/models/pi0.py` 和 `src/openpi/serving/websocket_policy_server.py`。已阅读所列推理关键入口；**未运行训练、评测或真机推理**。
- **训练入口（README）：** `uv run scripts/compute_norm_stats.py --config-name pi05_libero` → `XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 uv run scripts/train.py pi05_libero --exp-name=my_experiment --overwrite`；均为公开 flow head 微调示例，**不是**论文完整的离散/连续两阶段 co-training 复现。
- **策略服务（README）：** `uv run scripts/serve_policy.py policy:checkpoint --policy.config=pi05_libero --policy.dir=checkpoints/pi05_libero/my_experiment/20000`。命令中的路径是官方示例，并非表示本次已生成本地权重。
- **运行时真实链路：** `serve_policy.main → create_policy → policy_config.create_trained_policy`（载入权重、normalization stats、变换）→ `WebsocketPolicyServer._handler → Policy.infer → Pi0.sample_actions`（图像语言 prefix 建 KV cache，默认 10 次流场积分）→ 逆归一化 action chunk 通过 websocket 返回。实际训练配置须确保 `pi05` 模式；此流程**不包含**论文的显式文本高层 subtask 生成路径。
- **开源状态：** 官方 README 明言 π₀.₅ 的公开路径只支持 flow-matching head 的训练和推理；π₀.₅ base / LIBERO / DROID 权重公开，不代表 2025 论文所用所有家庭数据与高层语义训练阶段已复现。

## π₀ 官方源码核对（2026-11-06）

- **固定版本：** `215abfb217dbac7d5f1273282331b9b1866c0479`。
- **论文：** [π₀ 官方 PDF](../papers/pi0_arxiv_2410_24164.md)；**项目页：** [官方发布页](../sites/pi0.md)。
- **核对范围：** README 全文；`scripts/serve_policy.py`、`src/openpi/policies/policy_config.py`、`policy.py`、`src/openpi/serving/websocket_policy_server.py`、`src/openpi/models/pi0.py` 的完整服务推理与采样链路；未执行模型训练或真机测试。
- **通读：** 已完成
- **入口：** `uv run scripts/serve_policy.py policy:checkpoint --policy.config=pi0_aloha_sim --policy.dir=gs://openpi-assets/checkpoints/pi0_aloha_sim`；显式配置 π₀，避免默认环境选择到后继模型。
- **调用：** `main → create_policy → create_trained_policy → WebsocketPolicyServer._handler → Policy.infer → Pi0.sample_actions`；加载 checkpoint assets 的统计量，输入归一化，输出反归一化。
- **时间方向：** `compute_loss` 使用 `x_t=t*noise+(1-t)*actions`、`u_t=noise-actions`；`sample_actions` 从 t=1 以负 dt 积分至 0。图像语言 prefix 的 KV 缓存一次，state 位于 suffix。
- **权重：** README 列出 `gs://openpi-assets/checkpoints/pi0_base` 及 ALOHA/DROID 专家；完整自采预训练数据未全部公开。
- **显存估计：** README 为推理 >8 GB、LoRA >22.5 GB、全参 >70 GB；不等于本次实测。

## 2026-12-25 π₀ 代码核对

当前 Git HEAD `215abfb217dbac7d5f1273282331b9b1866c0479`。读取 README、`src/openpi/models/pi0.py`（compute_loss/sample_actions）、`pi0_config.py`、`src/openpi/training/config.py`。π₀ 默认动作维 32、horizon 50、token 长 48，`compute_loss` 用 tε+(1−t)A 与 ε−A，`sample_actions` 用 prefix KV 缓存与负 dt 从 t=1 积分到 0。实际维度须依据数据/机器人适配 transform。训练配置含 `pi0_libero`、`pi0_libero_low_mem_finetune`、`pi0_aloha_sim`。未执行训练或推理。
