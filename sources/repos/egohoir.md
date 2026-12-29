# EgoHOIR/EgoHOIR 官方评测代码

- **类型：** repo
- **原文：** https://github.com/EgoHOIR/EgoHOIR
- **固定源码：** 3b49b85bf84b893eff61ec81b09a847fcb1ab983
- **许可：** MIT 工具；四数据源单独条款。
- **通读：** 已完成
- **核对范围：** README、docs/spec/protocol/datasets/public-interface/synthetic-demo、pyproject CLI、三个 manifest、evaluate/evaluate_benchmark/scoring 与 registration/metrics 相关入口及测试。2026-12-29 核查。

Native hand/HOI 522条，Lite80，Stereo20；三 manifest SHA 与 docs/public-interface.md 逐一一致。41 Python AST 通过，131个原仓格式/提交/规格测试及21纯评分测试通过（首次临时盘不足，改用工作目录；本地NumPy2.3.5/SciPy1.17.0，非锁定版，缺trimesh，未运行完整3D配准和实际GT评测）。不含第三方原始GT、视频或重建模型权重。评分与提交本地验证并不代表已上传或官方评测。

- [知识节点](../../wiki/entities/paper-egohoir.md)
