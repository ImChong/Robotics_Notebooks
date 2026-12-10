# allenzren/open-pi-zero：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/allenzren/open-pi-zero
- **入库日期：** 2026-12-10
- **核对范围：** 固定提交 `c3df7fb062175c16f69d7ca4ce042958ea238fb7` 下的 `README.md`、`pyproject.toml`、`scripts/run.py`、`src/agent/train.py`、`src/agent/eval.py`、`src/model/vla/pizero.py` 与 `slurm/` 训练/评测脚本。
- **通读：** 已完成
- **核对的提交：** `c3df7fb062175c16f69d7ca4ce042958ea238fb7`
- **README：** https://github.com/allenzren/open-pi-zero/blob/c3df7fb062175c16f69d7ca4ce042958ea238fb7/README.md
- **维护方短描述：** Re-implementation of pi0 vision-language-action (VLA) model from Physical Intelligence - GitHub - allenzren/open-pi-zero: Re-implementation…
- **核对结论：** 该仓库是对 Physical Intelligence $\pi_0$ 视觉-语言-动作（VLA）模型的第三方 PyTorch 复现，基于 3B PaliGemma VLM 骨干与 0.315B 动作专家通过 Mixture-of-Transformers（MoT）及分块因果注意力掩码联合建模，并以 Flow Matching 损失训练动作块（action chunk）。统一实验启动入口为 `scripts/run.py`（基于 Hydra 实例化 `TrainAgent` 或 `EvalAgent`），支持 DDP 多机多卡训练、`torch.compile`、bfloat16 与 8-bit 优化器，评测侧当前接入了作者魔改版 SimplerEnv 仿真环境（Bridge 与 Fractal 任务）。仓库采用 MIT 许可，代码可完整离线阅读与配置，但训练需另行下载 PaliGemma 权重与 OXE/RLDS 数据集；本次核对为静态代码检查，未实际运行训练或仿真评测。
- [README.md](https://github.com/allenzren/open-pi-zero/blob/c3df7fb062175c16f69d7ca4ce042958ea238fb7/README.md)
- [scripts/run.py](https://github.com/allenzren/open-pi-zero/blob/c3df7fb062175c16f69d7ca4ce042958ea238fb7/scripts/run.py)
- [src/agent/train.py](https://github.com/allenzren/open-pi-zero/blob/c3df7fb062175c16f69d7ca4ce042958ea238fb7/src/agent/train.py)
- [src/model/vla/pizero.py](https://github.com/allenzren/open-pi-zero/blob/c3df7fb062175c16f69d7ca4ce042958ea238fb7/src/model/vla/pizero.py)
