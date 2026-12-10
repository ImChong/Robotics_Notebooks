# qirui-chen/MultiHop-EgoQA

> 来源归档（repo）

- **代码：** <https://github.com/qirui-chen/MultiHop-EgoQA>
- **核对快照：** [`95732fe`](https://github.com/qirui-chen/MultiHop-EgoQA/tree/95732fe219ae63378d32bbab915c077e77c17ead)
- **开放状态：** 已开源 MultiHop-EgoQA 数据集标注及 GeLM-7B（LLaVA 底座 + `<T></T>` 接地与显著性/相似度双分支定位头）训练和推理代码。
- **核对范围：** `baseline/gelm/train/train.py`、`baseline/gelm/model/{gelm_arch.py,grounding_head.py}`、`baseline/gelm/eval/inference_multihop_qa.py`。
- **通读：** 已完成

## 核心入口与模块

- 训练入口：`baseline/gelm/train/train.py:train()` 构建 `GelmMetaForCausalLM` 扩展 `<T>/<T_end>` 词表并联合优化语言自回归损失与 `grounding_head.py` 双分支定位头（Saliency BCE + Similarity MIL-NCE）。
- 推理评测：`baseline/gelm/eval/inference_multihop_qa.py` 读取 `VideoQATestset` 视频特征与问题，解码带 `<T>...</T>` 回答并输出多段离散时间窗。

## 对 wiki 的映射

- [`wiki/entities/paper-sa-ego-141-grounded-multi-hop-videoqa-in-long-form-egocentr.md`](../../wiki/entities/paper-sa-ego-141-grounded-multi-hop-videoqa-in-long-form-egocentr.md)
