# HWM-0-Preview-RoboDojo｜预览评测模型资产

- **模型卡：** <https://huggingface.co/HorizonRobotics/HWM-0-Preview-RoboDojo>
- **固定版：** [be62f272b2e005372bb1db19232952ed8e69bcdb](https://huggingface.co/HorizonRobotics/HWM-0-Preview-RoboDojo/tree/be62f272b2e005372bb1db19232952ed8e69bcdb)
- **核对范围：** 通读模型卡；检查固定版的配置、清单和文件列表。实际计算 `config.yaml` 的 SHA-256 与清单一致；未下载或验算 31.97 GiB 的权重本体。
- **通读：** 已完成

## 资产与接口

- 项目方注明这是 60,000 步 EMA 导出的 RoboDojo 推理资产，含 BF16 权重、配置、归一化统计及两组 tokenizer；无训练状态与完整 benchmark 结果。
- 面向 ARX X5 双臂，三路 RGB（头部、左右腕部），14 维状态与动作。输出 48 步绝对关节位置，默认 30 步后重规划、流匹配采样 10 步；不要把 48 步视作每次必执行长度。
- 模型卡记录的权重本体约 32 GiB，尚需激活和缓存，接入验证使用 H20。此项不是实测显存下界或速度指标。没有在模型卡元数据看到许可声明；不要用同集合其他模型许可替代。
- 模型卡给出 XPolicyLab `HWM_0_preview` 的部署说明；[源码可用性](../repos/horizonrobotics-hwm.md)需另行核对。它不是新版 HWM-0 项目页各项实验所用权重的证明。

## 关联
- [HWM-0 项目节点](../../wiki/entities/hwm-0.md)
