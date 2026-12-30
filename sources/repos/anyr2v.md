# AnyR2V：官方代码与私有审阅档案边界

- **原文：** <https://github.com/AnyR2V/AnyR2V/tree/453be06edb6c195d147d2519579e9d15ab91025b>
- **论文：** <https://arxiv.org/abs/2611.19830v1>
- **通读：** 已完成
- **核对范围：** README、CITATION（作者与论文一致）、LICENSE、ATTRIBUTIONS、全部项目专用 anyr2v 模块、训练/推理 shell、配置、全部 docs 与 hub_release 元数据。未逐文件通读 vendored Cosmos 运行时及锁文件所有条目，未下载私有审阅档案、未运行 GPU。
- **入库日期：** 2026-12-30

## 实际发布

根 Apache-2.0，Cosmos-Transfer2.5 运行时保留上游版权；权重另遵 NVIDIA Open Model License，录制数据由 R2V360 权利人决定。docs/downloads.md 要求论文随附的 private review link：053_dense.zip（154MB）、两段056车辆档案（各约104MB）及053_scene.zip（489MB），模型两段各3.035GB，拼接6,069,821,369字节、解压9,553,626,359字节。hub_release.json namespace 为 null，不能把预设 repo ID 视为已开放 HF 地址；目前未找到可公开取用的实际权重和完整数据。源码公开与资源可取用须分开。权重清单记录 SHA256 但未校验真实文件。

## 调用链

| 阶段 | 入口 |
|---|---|
| 准备场景 | anyr2v.conditions build / calibrate / render；scene.py 五组两轮ICP，alignment.py 时空配准，sample.py 29帧严格递增，raster.py投影布局 |
| 监督 | conditions.supervision 输出真实录制车辆七相机训练视频；training.read_train_index 拒绝训练/验证/测试场景交叉与目录越界 |
| 训练 | scripts/train.sh→anyr2v.training 检查→Cosmos train；8 GPU、batch1、累积4、峰值3e-5，需完整配对序列及分割文件 |
| 推理 | scripts/infer.sh→torchrun 8进程→anyr2v.infer.load_model→generate→decode→七路视频+run.json |
| 配置 | 7×29帧、720×1280、10fps、35步、guidance7、control_weight1、num_conditioning_frames0；真实车载参考只作对照 |

官方测试环境 Ubuntu22.04、Python3.10、PyTorch2.7.1/CUDA12.8、8×A100 80GB。基于 Cosmos-Transfer2.5-2B；tokenizer Cosmos-Predict2.5-2B，文本编码器 Cosmos-Reason1-7B 按 upstream.md 固定版本另取。作者说已复现两辆车14个视频，但这里未执行。公开示例档案的访问目前受限。

- [论文归档](../papers/anyr2v-arxiv-2611-19830.md)

本次静态 AST 解析 20 个项目 Python 模块通过；从原文件提取 checked_times 进行五个 CPU 断言（29 个严格递增时间戳通过，28个、重复、倒序和 NaN 拒绝），不代表完整运行或模型可用。
