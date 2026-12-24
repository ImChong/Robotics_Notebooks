# ForkTrack-Bench / TrackData

- **类型：** dataset
- **测试数据：** <https://huggingface.co/datasets/zgong313/ForkTrack-Bench>
- **固定版本：** [ce41804b2514071ce37d4fb8df8a90e588b53148](https://huggingface.co/datasets/zgong313/ForkTrack-Bench/tree/ce41804b2514071ce37d4fb8df8a90e588b53148)
- **训练数据：** <https://www.modelscope.cn/datasets/a597836509/TrackData>
- **论文：** <https://arxiv.org/abs/2611.39292>
- **许可证：** HF 和 ModelScope 数据卡 Apache-2.0；第三方 InteriorGS、SAGE-3D及avatar、机器人资产另核对。
- **核对范围：** 2026-12-24 读完 HF 卡、ModelScope API 完整 ReadmeContent（Code200）、三个 split txt、split_summary.json、三套完整 manifest.json；未下载全量配方、原始3DGS或训练压缩包。
- **通读：** 已完成

实际清单集合检查：837唯一训练档名、75唯一测试场景、6黑名单，三集合互斥。三套manifest各300唯一 episode ID、60场景，测试并集精确75；BFT120唯一group_id。STT manifest记录83个repair、10个manual retained，不能把配方的oracle审核当作策略成功。DT部分历史代码身份未记录。BFT审计共享前缀、按组划分，而不是将分支随机拆分。HF约188MB评测元数据/配方，训练34,103 episodes、837场景、3.80TiB 作者报告；未验证全量归档 SHA 或重放。场景外观与物理碰撞需额外 InteriorGS USDZ / collision mesh 和 Isaac Sim 4.5 资产。

- [TrackWAM](../../wiki/entities/paper-trackwam.md) · [官方仓库](../repos/trackwam.md)
