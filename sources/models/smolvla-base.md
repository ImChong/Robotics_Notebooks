# SmolVLA Base 官方模型

- **类型：** model / pretrained checkpoint
- **官方模型：** [lerobot/smolvla_base](https://huggingface.co/lerobot/smolvla_base)
- **版本：** [5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6](https://huggingface.co/lerobot/smolvla_base/tree/5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6)
- **许可：** Apache-2.0（模型卡，依赖模型/数据另查）
- **论文：** [arXiv:2506.01844](https://arxiv.org/abs/2506.01844)
- **代码：** [LeRobot](https://github.com/huggingface/lerobot)
- **文档：** [SmolVLA](https://huggingface.co/docs/lerobot/smolvla)
- **核对范围：** 2026-12-26 读取官方模型卡全文、模型 API 与固定 revision 文件树、config.json、policy_preprocessor.json、policy_postprocessor.json，以及官方 SmolVLA 文档、LeRobot 9f4476652dc4371618fcbe1607620e2e3b9e46a2 对应策略与 common/flow_matching.py。权重文件大小/散列来自 Hub LFS 元数据；未下载主体权重或运行模型。
- **通读：** 已完成

## 工程接口（固定版本）

| 项 | 配置 / 文件证据 |
|---|---|
| checkpoint | model.safetensors，906,712,520 字节（约 906.7 MB，864.7 MiB），LFS SHA256 7cd549ac2351fb069c0ddb3c34ad2d09cfc92b56a15dccdfc2e41467aaca01eb，公开非 gated |
| 参数 | 论文 450M；Hub 约 0.5B（四舍五入）；根模型 SmolVLM2-500M-Video-Instruct |
| 外部输入 | n_obs_steps=1，state 6 维；camera1/2/3 均声明 3×256×256；模型内部 resize-with-pad 512×512；task tokenizer 48 token |
| 外部输出 | action 6 维，chunk_size=50，默认 n_action_steps=50；内部 state/action 上限32维 padding，不是外部关节数 |
| 生成 | num_steps=10；16 VLM 层，0.75 expert 宽度；每两层自注意力; load_vlm_weights=true，freeze_vision_encoder、train_expert_only、train_state_proj=true |
| 预处理 | rename、batch、换行、tokenizer、设备、mean/std；视觉 IDENTITY；统计元数据仍用 observation.image/image2/image3，而模型配置用 camera1/2/3，须以当前处理器与数据 schema 核验 |
| 后处理 | action mean/std 反归一化后 CPU；两个统计文件各640字节（同一 LFS SHA256 490ab239d96e263687c0b2e386a0afbc235a2eceb9857c36ed32f2f162a3e7c8） |

模型卡用途是基座微调而非对所有硬件零样本可用；裸文件大小不等于运行显存。模型卡示例先调用 preprocess(frame)，又把原始 frame 送进 select_action；当前源码要求预处理后的 token/state/image batch，不能照抄。现行官方部署文档采用 lerobot-rollout，而模型卡还保留较早 lerobot-record 带 policy 的调用方式。复现须固定软件版本、微调任务、相机关节语义、归一化、控制频率。

官方文档建议以 50 条示范（五个位置各十条）为起点；A100 单卡约4小时20k steps 为文档示例，不是 3070 实测或预训练成本。

## 对 wiki 的映射

- [SmolVLA](../../wiki/entities/paper-smolvla.md)
- [LeRobot](../../wiki/entities/lerobot.md)
