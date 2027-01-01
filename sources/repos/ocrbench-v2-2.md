# OCRBench v2.2 官方实现与数据

- **代码：** https://github.com/Yuliang-Liu/MultimodalOCR/tree/main/OCRBench_v2_2
- **固定版本：** 40420f89f855551acf3c2055f5b757d44e6be5c3
- **榜单：** https://99franklin.github.io/ocrbench_v2.2/ （网页默认私有，载入 [2026.12 数据源](https://99franklin.github.io/ocrbench_v2.2/data/leaderboard_data.js)，生成于 2026-12-26 10:27:53）
- **数据：** https://huggingface.co/datasets/ling99/OCRBench_v2_2 （revision b205d7d343c8fddb8858738cfde99c45039e6bbd）
- **核对范围：** README、judge 对照 README、评分入口与 get_score.py、scoring_utils.py、公开预测/评分 JSON 全量结构、官方榜单 JS 与数据 API；未完整逐行审核所有指标实现或运行完整模型判官。
- **通读：** 未完成

## 核验

- [README](https://github.com/Yuliang-Liu/MultimodalOCR/blob/40420f89f855551acf3c2055f5b757d44e6be5c3/OCRBench_v2_2/README.md) 与 [多 judge 对照](https://github.com/Yuliang-Liu/MultimodalOCR/blob/40420f89f855551acf3c2055f5b757d44e6be5c3/OCRBench_v2_2/judge_leaderboards/README.md)；代码根 LICENSE MIT，数据 README 明确仅非商业研究，不能把 MIT 当数据许可。
- [eval.py](https://github.com/Yuliang-Liu/MultimodalOCR/blob/40420f89f855551acf3c2055f5b757d44e6be5c3/OCRBench_v2_2/eval_scripts/eval.py) 逐项调用任务指标、vqa/translation judge；[get_score.py](https://github.com/Yuliang-Liu/MultimodalOCR/blob/40420f89f855551acf3c2055f5b757d44e6be5c3/OCRBench_v2_2/eval_scripts/get_score.py) 聚合跳过 ignore=true/无有效 score，未见样本不自动算失败。生产评估需要记录覆盖率和忽略计数。CDM 缺乏 TeX 工具时回退字符编辑距离，需标明。默认 Qwen3.5-9B，温度0，判分缓存、规则离线模式。
- HF API 公共 zip 约 563,346,480 B（仓库存储，未下载），Dataset Viewer schema 只有图像列 2468 rows，不等于 2605 问答；论文 A.14 与样例 2467 唯一 image_path，对 viewer 多出的 1 行未独立定位，不擅自等同。
- 官方两组 example_pred / example_eval 各 2605 条 public（1816 EN，789 CN），2467 唯一路径。本地实际运行官方 get_score.py（不调用 API），Qwen4-35B-A3B 英64.97、中81.53；Muse-Glimmer-1.5-30B 英62.07、中73.25。与 v3 表6/7 的65.2/81.6 和62.1/73.5略差；不是重新推理，可能是版本/缓存/判官波动，未确认具体原因。相同缓存改成 sample-equal 分别63.95/83.75、60.09/75.95。独立三题 fixture 验证 task-equal 为0.5、sample-equal 为2/3，2/2 通过。
- 官方 Markdown 测试尝试运行因环境缺少 tqdm 未能导入；未运行全量评测或私有数据。环境没有判官服务，不把缓存聚合称为模型复现。

## Wiki

- [OCRBench v2.2](../../wiki/entities/paper-ocrbench-v2.md)
