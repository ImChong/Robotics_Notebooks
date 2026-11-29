# LUMIA-Group/PonderLM-2 — 官方预训练与推理实现

- **类型：** repo
- **主来源：** https://github.com/LUMIA-Group/PonderLM-2
- **核对版本：** [GitHub fa784be](https://github.com/LUMIA-Group/PonderLM-2/tree/fa784bece621b989fb008c59b0fd8d282fa9c73c)；[Pythia 1.4B 示例权重 396da58](https://huggingface.co/zeng123/PonderLM-2-Pythia-1.4b/tree/396da58877a060af3685ec9e48897beea417747f)。
- **核对范围：** 仓库 README 与许可、Pythia-70M 启动脚本、模型切换、预训练工作流与 GPT-NeoX/Llama 循环；检查 1.4B 模型卡、配置、权重文件清单和随权重发布的 GPT-NeoX 预填充/解码分支。源码级核对，未重训或执行权重推理。
- **通读：** 已完成
- **开放状态：** 训练与推理代码 Apache-2.0；仓库列出 [Pythia-410M](https://huggingface.co/zeng123/PonderLM-2-Pythia-410m) 和 [Pythia-1.4B](https://huggingface.co/zeng123/PonderLM-2-Pythia-1.4b)，以及 26B-token 小语料对照所用的 [uint16smallpile](https://huggingface.co/datasets/hyq718/uint16smallpile)。不将其描述为整套 300B 预训练环境或全部模型权重。

## 可运行入口与版本注意事项

1. 预训练：[`scripts/quickstart_ponderlm2_pythia_70m.sh`](https://github.com/LUMIA-Group/PonderLM-2/blob/fa784be/scripts/quickstart_ponderlm2_pythia_70m.sh) 进入 `llamafactory-cli train`，通过 `--stage pt` 调 `run_pt`，`--patch_method ours` 由 `model/loader.py` 切换 GPT-NeoX/Llama 类。分别设置潜步数与 Jacobi 更新次数，不能互换。
2. 推理：1.4B checkpoint 的 `auto_map` 载入随权重发布的 [`modeling_gpt_neox.py`](https://huggingface.co/zeng123/PonderLM-2-Pythia-1.4b/blob/396da58877a060af3685ec9e48897beea417747f/modeling_gpt_neox.py)。有缓存对象、但还无缓存内容时，预填充先迭代多位置隐藏状态，再在交错序列上建缓存；已有缓存时，真 token 前向、末层状态回灌前向、输出头读出。模型卡示例显式传 `use_cache=True`；[发布配置](https://huggingface.co/zeng123/PonderLM-2-Pythia-1.4b/blob/396da58877a060af3685ec9e48897beea417747f/config.json) 写着默认 `use_cache: false`、单潜步与 4 轮 Jacobi。此代码分支不能当作任意潜步数的通用解码器。
3. 随机轮数：论文 §3.2 / 附录 E 对照 2 或 3 轮。当前 GitHub 的 Llama 实现用 `torch.randint(2, 4)`（2 或 3），GPT-NeoX 实现用 `torch.randint(2, 5)`（2、3 或 4），公开 1.4B 配置的预填充设为 4。复现时应固定骨干、提交、checkpoint 与轮数，不直接拿一个 README 标志替代日志中的实际采样。
4. 作者模型卡走 `trust_remote_code`，会执行模型库的 Python。部署前固定修订、审阅代码、隔离运行，勿当成无需定制的普通 GPT-NeoX 权重。

**关联**：[论文归档](../papers/ponderlm-2.md) · [PonderLM-2 Wiki](../../wiki/entities/paper-ponderlm-2.md)
