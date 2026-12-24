# 4DTac 模型发布

- **模型仓：** <https://huggingface.co/Haoming99/4DTac>
- **核对日期：** 2026-12-24
- **核对范围：** 模型 README 全部内容及代码仓 docs/CHECKPOINTS.md（文件布局、依赖、许可与限制）。未下载 checkpoint 大文件或独立跑 SHA256、模型推理。
- **通读：** 已完成
- **许可：** CC BY-NC-SA 4.0；N0-TWAM-base 初始权重亦同许可，上游其他模型保留各自许可。
- **Wiki：** [4DTac](../../wiki/entities/paper-4dtac.md)。

| 目录 | 内容 |
|---|---|
| univtac_renderer, libero_renderer, real_renderer | Stage1 renderer_final.pt |
| univtac_4dtac, univtac_flexpi | 同配方仿真比较 |
| libero_4dtac | LIBERO/Plus checkpoint |
| real_4dtac, real_flexpi | UR5 模拟数据训练 |
| data/univtac_moge_scale.json | 尺度校正 |
| SHA256SUMS.json | 文件校验清单 |

模型卡声明每个策略目录含 config.yaml、归一化统计、step_005000.pt；UR5 还含相机内参、状态约定、文字编码缓存等，4DTac 额外 tactile/ 模块需要 twin kinematics。MoGe-3等模型另行下载。代码 MIT 不意味着权重可商用。
