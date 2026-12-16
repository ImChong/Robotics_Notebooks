# LoopDrive 官方源码与权重

- **类型：** 项目页、代码仓库和检查点
- **项目页：** https://victorvv-1024.github.io/LoopDrive/
- **代码：** https://github.com/AFARI-Research/LoopDrive
- **代码固定版本：** [2626255371cb87053c79132b44a6f7cb38551e4d](https://github.com/AFARI-Research/LoopDrive/tree/2626255371cb87053c79132b44a6f7cb38551e4d)
- **权重固定版本：** [AFARI-Research/LoopDrive 7900c84](https://huggingface.co/AFARI-Research/LoopDrive/tree/7900c849b3276945ef6ca31b9e98c03c9a654c2f)
- **原论文：** https://arxiv.org/abs/2612.06316v1
- **协议：** GitHub 代码 Apache-2.0；本次未从 HF 模型卡核实独立权重许可证，请分别核对底座、权重、评测数据。
- **核对范围：** 官方项目页方法和结果、README、NAVSIM 配置、评测入口、模型及代理、HF 文件清单。未下载或运行权重。
- **通读：** 已完成

| 入口 | 核对内容 |
|---|---|
| `scripts/eval_navtest.sh` / `eval_navhard.sh` | 独立协议的评测 wrapper，绑定输入布局、DINO 权重、检查点与缓存 |
| `evaluate_loopdrive.py` | 用官方 loader 按 token 推理并导出；双阶段各有预测键；外部 scorer 评分后逐行检查完整性 |
| `LoopDriveAgent` / `LoopDriveModel` | 严格 checkpoint 载入、配置循环步数、合并 MLP LoRA；候选生成后由独立 scorer 选轨迹 |
| `distill_loopdrive.py` / `train_loopdrive.py` | 公开两阶段训练入口；ImageNet 与 NAVSIM 等外部数据需另备 |

[独立详情](../../wiki/entities/paper-loopdrive.md)
