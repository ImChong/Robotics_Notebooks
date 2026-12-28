# WSP4VLA 官方实现

- **地址：** https://github.com/DSBA-Lab/WSP4VLA
- **论文：** https://arxiv.org/abs/2612.41035
- **项目：** https://dsba-lab.github.io/WSP4VLA/
- **核对范围：** 2026-12-28 固定提交 [d3696207](https://github.com/DSBA-Lab/WSP4VLA/tree/d3696207de5e49d9a8e63f15f443beb96e433306)；阅读 README、benchmarks/README、wsp4vla/edit.py、policy.py、vision.py、benchmarks/fit.py、rollout.py、environments.py 与结果表。实际运行 `python results/reproduce.py --check`，返回所有复算表及图计数与 results/tables.md 一致。
- **开放范围：** 源代码、任务分割、四个试验结果 CSV、复算脚本公开；根目录与 pyproject 未发现明确代码许可证，docs/assets/dsba-LICENSE.txt 只针对标志资产。原始模型/仿真资产来自各自提供者；未见统一预编辑策略权重发布。
- **运行入口：** `benchmarks.rollout collect` 固定初态和噪声种子，rotation 同动作重放验证 state 和 wrist 完全相同，保存 NPZ；`benchmarks.fit` 通过 Policy.features 的前向 pre-hook 记录投影输入、构建 Calibration/References，edit.fit 以 float32（double权重例外）构造正则 Gram 和 Cholesky、保存 safetensors delta。旋转更新先转 FP16。Policy.apply_update 对 profile、layer、base SHA256 作校验，不允许反复施加同一更新；`benchmarks.rollout evaluate` 在 clean 与扰动输入闭环逐 chunk 执行，输出同 task/start/seed 对照 CSV。公开适配器以 CPU 为目标（LeRobot 0.7.1，单线程 rollout/双线程拟合），官方原 rotation 实验另一后端，结果复算不等于重跑。
- **限制：** 本机缺 PyTorch/仿真器，未跑 toy solver、模型或闭环；密集 12288×12288 FP32 Gram 约604 MB（十进制，不含临时矩阵/其他内存），不是小模型全流程显存结论。
- **关联：** [原文归档](../papers/wsp4vla_arxiv_2612_41035.md) · [项目页](../sites/wsp4vla.md) · [实体](../../wiki/entities/paper-wsp4vla.md)
