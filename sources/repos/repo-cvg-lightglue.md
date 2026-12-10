# cvg/LightGlue：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/cvg/LightGlue
- **入库日期：** 2026-12-10
- **核对范围：** 固定提交 `5a650c444718caffc2669dc0094cde908f42dd73` 下的 `README.md`、`pyproject.toml`、`requirements.txt`、`benchmark.py`、`lightglue/__init__.py`、`lightglue/lightglue.py`、`lightglue/utils.py` 与特征提取器封装（`superpoint.py`、`disk.py`、`aliked.py`、`sift.py`、`dog_hardnet.py`）。
- **通读：** 已完成
- **核对的提交：** `5a650c444718caffc2669dc0094cde908f42dd73`
- **README：** https://github.com/cvg/LightGlue/blob/5a650c444718caffc2669dc0094cde908f42dd73/README.md
- **维护方短描述：** LightGlue: Local Feature Matching at Light Speed (ICCV 2023)
- **核对结论：** 该仓库为 ICCV 2023 论文《LightGlue: Local Feature Matching at Light Speed》的官方推理实现（训练与评测代码另行托管于 `cvg/glue-factory`），采用 Apache-2.0 许可。核心包 `lightglue` 封装了 `LightGlue` 匹配网络（由多层 `TransformerLayer` 自/交叉注意力、`TokenConfidence` 早停与点剪枝及 `MatchAssignment` 双 Softmax 匹配头构成）以及五种局部特征提取器（`SuperPoint`、`DISK`、`ALIKED`、`SIFT`、`DoGHardNet`），并通过 `lightglue.utils.match_pair` 与 `benchmark.py` 提供端到端图像对匹配与性能测试入口。模型支持 FlashAttention、半精度及 `torch.compile`，且已集成至 Hugging Face `transformers`；本次核对为静态源码审查，未执行推理、权重要求下载或耗时基准测试。
- [README.md](https://github.com/cvg/LightGlue/blob/5a650c444718caffc2669dc0094cde908f42dd73/README.md)
- [lightglue/lightglue.py](https://github.com/cvg/LightGlue/blob/5a650c444718caffc2669dc0094cde908f42dd73/lightglue/lightglue.py)
- [lightglue/utils.py](https://github.com/cvg/LightGlue/blob/5a650c444718caffc2669dc0094cde908f42dd73/lightglue/utils.py)
- [benchmark.py](https://github.com/cvg/LightGlue/blob/5a650c444718caffc2669dc0094cde908f42dd73/benchmark.py)
