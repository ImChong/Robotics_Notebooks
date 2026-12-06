# Tacinf: A Unified Tactile Infrastructure for Robot Manipulation

- **类型：** paper（arXiv 预印本）
- **作者与单位：** Qiwei Wu、Xiangyu Chen、Xin Xiang、Rui Zhang 等；NVIDIA、香港科技大学（广州）、剑桥大学。
- **原文：** [arXiv:2611.29240v1](https://arxiv.org/abs/2611.29240v1) · [PDF](https://arxiv.org/pdf/2611.29240v1) · [HTML](https://arxiv.org/html/2611.29240v1)，2026-11-22 提交。
- **项目主页：** [Tacinf](https://tacinf.github.io/)
- **核对范围：** 47 页 PDF 正文第 1–5 节及附录 A–E（接口、任务、补充评测、触觉仿真标定与 Tacumi 同步）；对照项目资源和源码入口。
- **通读：** 已完成
- **归纳节点：** [Tacinf 统一触觉基础设施](../../wiki/entities/paper-tacinf.md)

| 模块 | 已核对的公开入口 |
|---|---|
| Tabero | [Isaac Lab 基准和推理客户端](https://github.com/NathanWu7/Tabero/tree/07e01d15369399a09f9898957d4a59e953be97ca)；[触觉操作数据](https://huggingface.co/datasets/china-sae-robotics/Tactile_Manipulation_Dataset) |
| VTLA | [Tabero-VTLA 训练与推理](https://github.com/NathanWu7/Tabero-VTLA/tree/1ed9cf44c05bc63fa3b3dbc0ca83ce9dbc8b7b2e)；[Tabero 权重](https://huggingface.co/NathanWu7/pi0_lora_tacfield_tabero) |
| Tacumi | [项目页](https://tacinf.github.io/#tacumi-resources) 的手柄基座及机器人侧末端 STEP 链接；[手持数据](https://huggingface.co/datasets/xiangxin0923/taco_pick_and_place_umi_current)。有结构件不等于全部软硬件可独立复现。 |
| Taco | [Taco 评测和真机客户端](https://github.com/xiangixn/Taco/tree/e721ee7d6ae5be4f5316a22c7935393547032379)；[T2-VLA 训练／推理服务](https://github.com/NathanWu7/T2-VLA/tree/53495aded6bf2c476a02ad39847234252c2faa1e)；[运行资产](https://huggingface.co/datasets/xiangxin0923/Taco-assets)；[三源混训权重示例](https://huggingface.co/xiangxin0923/pi05_lora_tacfield_pick_and_place_vr_sim_umi_nostate/tree/107f28be4f7f5c593b007ba0ae58561e83cee71b) |

四个代码仓均有 Apache-2.0 许可文本；模型基座、权重、数据和第三方资产不自动沿用此许可。核对公开源码，未下载权重、接真机或运行 GPU 仿真。
