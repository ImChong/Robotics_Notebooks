# SparseDriveV2 官方源码、词表与权重

- **类型：** repo / model
- **代码：** [swc-17/SparseDriveV2](https://github.com/swc-17/SparseDriveV2)，Apache-2.0
- **版本：** main 696ef77924eb9e0a4b4047d013a50e9854bfa026；bench2drive e42ea59dd4946238dc65097495a9aa0708121fae
- **模型：** [wenchaosun/SparseDriveV2](https://huggingface.co/wenchaosun/SparseDriveV2/tree/42c15531aa6cb18c7360dd0377cfc1c221280597)，非 gated；模型卡没有明确权重 license，代码许可不自动覆盖数据、权重。
- **核对范围：** 2026-12-26 官方仓 README、LICENSE、NAVSIM docs/train_eval.md，sparsedrive_config/model/agent/custom_decoder.py、训练脚本，Bench2Drive README、docs/quick_start.md、stage2 配置、Hub 模型卡及 API 文件树，四组原始 path/velocity NPY 实际下载、只读 numpy load（allow_pickle=False）、shape、dtype、有限值、SHA256 校验。未下载/反序列化大型 checkpoint、pickle 或启动仿真。
- **通读：** 已完成

| 资产 | 字节（Hub LFS 元数据） |
|---|---:|
| NAVSIM v1 92p2.ckpt | 536373288 |
| NAVSIM v2 90p3.ckpt | 542724808 |
| B2D stage1.pth | 907962561 |
| B2D stage2.pth | 887103732 |
| NAVSIM trajectory_1024_256.npz | 67109400 |
| B2D trajectory_1024_256_b2d.npz | 37749272 |

- 4 组原始 anchor 下载 SHA256 与 LFS 一致：NAVSIM path (1024,50,3) float64、velocity (256,8) float64，B2D path (1024,15,2) float64、velocity (256,6) float32；全部数值有限。没有把 npy 的第三维当成速度；NAVSIM 轨迹输出有 x,y,heading。
- NAVSIM `SparseDriveModel.forward` 编码图像与8维状态；`TrajectoryHead` 载入冻结 path/vel/trajectory NPZ 和 mask，实际实现重复预计算稠密词表到 batch 上后用 gather 裁剪；不是内存中从不出现262144条轨迹。CustomTransformerDecoder 两层 topk，最后 path/velocity embedding 求和、变形聚合、自注意力、指标头，argmax 取对应轨迹。v1脚本覆盖 velocity_filter_num=[64,20]；默认 v2 为 [64,10]。v2预测分数没有独立 extended comfort head，最终公式用其余子指标；不把推理头等同于完整官方 EPDMS 评估。
- main 训练入口 docs/train_eval.md，编译 CUDA deformable aggregation，缓存 dataset/metric，准备 anchor 与 ResNet34，分别 run_training.py、run_pdm_score_navtest_v1/v2 脚本。README 当前公开 checkpoint 表为 PDMS 92.22、EPDMS*87.04/EPDMS90.38，区别于初版论文92.0、86.7/90.1。
- bench2drive 分支 quick_start.md 要求 Python3.8、torch2.0.1+cu118、CUDA op 与 CARLA/Bench2Drive 数据；stage1/2 checkpoint 和数据索引可下载，公开 stage2 config `depth=50`，符合 Appendix A。评估 `scripts/eval_b2d_multi.py`，无需把 NAVSIM 模型直接用于 CARLA；训练数据许可、模拟器、依赖版本仍需单独核查。

## 映射
- [原文](../papers/sparsedrivev2_arxiv_2603_29163.md)
- [SparseDriveV2](../../wiki/entities/paper-sparsedrivev2.md)
