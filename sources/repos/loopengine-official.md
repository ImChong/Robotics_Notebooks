# LoopEngine 官方代码

- **代码：** <https://github.com/BofangJia/LoopEngine>
- **固定版本：** <https://github.com/BofangJia/LoopEngine/tree/f40f7b5bf3361dbba9fe54e4c556f29e258fe302>
- **项目页：** <https://bofangjia.github.io/LoopEngine/>
- **论文：** <https://arxiv.org/abs/2612.06147v1>
- **模型：** <https://huggingface.co/collections/bofang1227/loopengine>
- **许可：** 源码 Apache-2.0；第三方模拟器、权重、数据与资源适用各自许可。
- **核查日期：** 2026-12-05
- **开放范围：** LIBERO 和 RoboTwin 2.0 的训练、推理和基准脚本；非真机复现包。

## 入口核查

- 仿真入口 loopengine.loop 生成每轮独立 eval 和用于训练的 collect 作业；运行态在 rollout.py 派发仿真 worker。采集完成后才将该目录传给 loopengine.train。
- advantage.py 将成功决策、同条件相对优势非零的决策分开；每轮的 train.json 保存完成标志与下一轮的 OpenPI 步。
- CPU 验证 CLI 帮助和四组 NumPy 逻辑断言：齐一当前标签在跨轮相反时产生优势、混合组有正负优势、当前与前轮同标签时无优势、成功行与相对行分离。未跑模拟评测、GPU 训练或真机，不曾下载权重。

## 对 wiki 的映射

- [LoopEngine](../../wiki/entities/paper-loopengine.md)
