# LogosIntelligenceLab/Humaniom-WBC

- **URL：** <https://github.com/LogosIntelligenceLab/Humaniom-WBC>（ed1ca540e17597fd6f57db695667f6a064586ae9）
- **权重：** <https://huggingface.co/SuLvXiangXin/Humaniom-WBC-G1-v1.0>（f645fd90e65c089cd92e986b553f158468d088a2）
- **核对范围：** README 全文、docs/algorithm.md 全文、训练与评估文档关键入口、`scripts/wbc_supermimic/train.py`、`SuperMimic` 算法更新、`scripts/wbc/eval_sim2real/__main__.py` 与 sim.py、observations.py、公开 YAML 完整布局与 ONNX I/O；未遍读全部源文件，未运行全量训练或仿真。
- **通读：** 已完成

代码 Apache-2.0，HF权重4个文件，未列明确权重许可证；需看第三方条款。四本体 G1/R1/H2/RP1，分别对应 dense/sparse任务，不是共享同一权重。PPO `scripts.wbc.train`、SuperMimic `scripts.wbc_supermimic.train`，共享环境与奖励；后者每迭代采样1步、replay世界模型、热身后32步想象更新。训练4,096 env/GPU，默认24k SuperMimic迭代、4k PPO；发布EMA dense G1 为60k迭代，不是默认24k或约1h训练的精确 checkpoint。导出 `scripts.wbc.export` 校验32组 PyTorch/ONNX（上游实现）；评估 `scripts.wbc.eval_sim2real`；MuJoCo CPU 200Hz物理、50Hz actor，decimation4。

下载官方 policy.onnx（SHA-256 06b379aa6590cf9f0507a628543d7cc5f14d83b8c9257f4df23c8e24eb723585）、policy.yaml（8bbe00abdd273afa7fabf29a3f3d305d2daae1c8e67895723c2822e8660809c9）。ORT CPU 真实输入三组无 batch [535]、[304]、[288]，输出[29]。最初按合并1127输入的断言不成立，改按三个实际输入执行8/8零值/合成正态输入，输出有限。未做语义正确性/真实闭环测试，未运行完整 MotionDecode。

[技术博客](../sites/humaniom-wbc.md) · [对应实体](../../wiki/entities/humaniom-wbc.md)。
