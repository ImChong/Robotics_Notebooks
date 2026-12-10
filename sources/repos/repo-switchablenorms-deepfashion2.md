# switchablenorms/DeepFashion2：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/switchablenorms/DeepFashion2
- **入库日期：** 2026-12-10
- **核对范围：** 固定提交 `fdf5ac3235578f55867c882595a57532d19329ec` 下的 `README.md`、`evaluation/evaluation.md`、`evaluation/deepfashion2_to_coco.py`、`deepfashion2_api/PythonAPI/setup.py`、`deepfashion2_api/PythonAPI/deepfashion2_test.py` 与 `deepfashion2_api/PythonAPI/deepfashion2_retrieval_test.py`。
- **通读：** 已完成
- **核对的提交：** `fdf5ac3235578f55867c882595a57532d19329ec`
- **README：** https://github.com/switchablenorms/DeepFashion2/blob/fdf5ac3235578f55867c882595a57532d19329ec/README.md
- **维护方短描述：** DeepFashion2 Dataset https://arxiv.org/pdf/1901.07973.pdf
- **核对结论：** 该仓库为 CVPR 2019 服饰理解基准数据集 DeepFashion2（arXiv:1901.07973）的官方数据说明与评测工具库，收录 491K 图像、801K 服饰实例（13 类，带边界框、像素分割掩码与 294 个类别定义关键点）及 873K 电商-消费者配对样本（训练 391K / 验证 34K / 测试 67K）。仓内提供将原始 JSON 标注转换为 COCO 格式的 `evaluation/deepfashion2_to_coco.py`、基于 `pycocotools` Cython 扩展的检测/关键点/分割评测脚本 `deepfashion2_test.py`，以及跨域服饰检索评测脚本 `deepfashion2_retrieval_test.py`。数据集图像本身托管于外部 Google Drive（需填写申请表获取解压密码），仓库未附带统一 `LICENSE` 文件；本次核对仅静态审查文档与 Python 评测脚本，未编译 Cython 扩展或下载数据集图像。
- [README.md](https://github.com/switchablenorms/DeepFashion2/blob/fdf5ac3235578f55867c882595a57532d19329ec/README.md)
- [evaluation/evaluation.md](https://github.com/switchablenorms/DeepFashion2/blob/fdf5ac3235578f55867c882595a57532d19329ec/evaluation/evaluation.md)
- [evaluation/deepfashion2_to_coco.py](https://github.com/switchablenorms/DeepFashion2/blob/fdf5ac3235578f55867c882595a57532d19329ec/evaluation/deepfashion2_to_coco.py)
- [deepfashion2_api/PythonAPI/deepfashion2_test.py](https://github.com/switchablenorms/DeepFashion2/blob/fdf5ac3235578f55867c882595a57532d19329ec/deepfashion2_api/PythonAPI/deepfashion2_test.py)
