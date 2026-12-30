# Improving Generalist Policies via Contrastive Flow at Test-Time

- **原文：** [arXiv:2612.27445v2](https://arxiv.org/abs/2612.27445v2) · [PDF](https://arxiv.org/pdf/2612.27445v2) · [项目](https://contrastflow.github.io/) · [代码](https://github.com/dwipddalal/ContrastFlow)
- **作者：** Dwip Dalal、Chahit Jain（共同一作）、Aditya Potnis、Paul Pamichev、Yanlin Chen、Svetlana Lazebnik、Unnat Jain（UIUC、Apple、UC Irvine）。
- **版本：** 2026-12-22 v2；官方仓库固定提交 `ed0071c5d535c060c6fee9c71790dd8e934028e7`。
- **通读：** 已完成
- **核对范围：** HTML 只覆盖正文，另读取29页 PDF 全文、附录 A–F、S1–S13 表及 S1–S22 图注、项目页文字、README、LICENSE 和关键源码；未独立运行模型/真机，不声称逐帧复看全部视频。
- **证据：** 主文表1–6；附录A示范/模型微调，B逐条件与滴定液位判据，C CFG 组合，D末端方差/偏差及配对中心干预，E注意力消融，F采集设置。代码与论文真机加速实现不能视作完全相同。
- **授权：** 仓库 MIT、第三方 LIBERO-PRO 场景保留原许可证；基础 π0.5 与 Cosmos3 检查点不随代码发布，模型各自条款需核对。

## 固定源码入口

- [README](https://github.com/dwipddalal/ContrastFlow/blob/ed0071c5d535c060c6fee9c71790dd8e934028e7/README.md)
- [π0.5 guidance](https://github.com/dwipddalal/ContrastFlow/blob/ed0071c5d535c060c6fee9c71790dd8e934028e7/contrastflow/guidance.py)：双 Prefix、首步不引导、10步负时方向 Euler。
- [Attention sink](https://github.com/dwipddalal/ContrastFlow/blob/ed0071c5d535c060c6fee9c71790dd8e934028e7/contrastflow/sinks.py)：固定高峰及邻域过滤。
- [Cosmos3 guidance](https://github.com/dwipddalal/ContrastFlow/blob/ed0071c5d535c060c6fee9c71790dd8e934028e7/contrastflow/cosmos3/guidance.py) 与 [mask mapping](https://github.com/dwipddalal/ContrastFlow/blob/ed0071c5d535c060c6fee9c71790dd8e934028e7/contrastflow/cosmos3/masks.py)。
- [RoboLab 协议回归测试](https://github.com/dwipddalal/ContrastFlow/blob/ed0071c5d535c060c6fee9c71790dd8e934028e7/benchmarks/robolab/test_cosmos3_protocol.py)：两项原始 unittest 已通过，26个 Python AST 通过；未安装 torch，另三项客户端测试未执行。无 GPU、模型/真机复现。
- 论文报告的低额外时延来自上一时刻掩码缓存与 batched 前向、Triton；当前 π0.5 实现强制 eager，不能拿此代码声称论文同样时延。

## 知识映射

- [ContrastFlow](../../wiki/entities/paper-contrastflow.md)
