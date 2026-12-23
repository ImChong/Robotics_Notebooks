# Platonic Reasoning 官方代码与模型

- **仓库：** <https://github.com/galilai-group/platonic-reasoning>
- **固定提交：** <https://github.com/galilai-group/platonic-reasoning/tree/214d2d8e9025b4cea17d89783381f972a8bfdb9d>
- **论文：** <https://arxiv.org/abs/2611.41696>
- **许可证：** MIT
- **核对范围：** 固定 README、docs/USAGE.md、docs/REPRODUCE.md、platonic_reasoning/__init__.py 与 reasoner.py；关联模型卡。anchors.py 独立原始文件读取超时；未逐文件审查全仓，也未跑模型。
- **通读：** 已完成

- [USAGE](https://github.com/galilai-group/platonic-reasoning/blob/214d2d8e9025b4cea17d89783381f972a8bfdb9d/docs/USAGE.md) 与 [REPRODUCE](https://github.com/galilai-group/platonic-reasoning/blob/214d2d8e9025b4cea17d89783381f972a8bfdb9d/docs/REPRODUCE.md) 提供加载、运行、训练/评测复现指令；固定 prh-proof 5f66089，SLURM launchers，runs.csv 配方。
- `platonic_reasoning/__init__.py` from_pretrained 由 config kind 分发；`reasoner.py` PlatonicReasoner.from_pretrained、embed、embed_simulation、map、hypotheses、context、prompt、messages、ask。RidgeMap 标准化输入、岭映射、归一化，physics 1408D → 384D float64。hypotheses 对中心化归一向量与 corpus dirs 点积并稳定排序；ask 组 message 经 OpenAIChat HTTP /chat/completions；默认 gpt-oss-120b。原始物理 embed_simulation 四帧 [4,H,W,C] 加 JSON，补齐 z 轴分量、RevIN 标准化，Walrus hook 取选定 block 最后时间并空间均值。
- [公开 physics 模型](https://huggingface.co/galilai-group/platonic-reasoner-physics)：100-pair ridge map、33M BERT-S、1,266 描述库；不是论文 10-pair 实验权重。
- [公开 photo captioner](https://huggingface.co/galilai-group/platonic-captioner-photo)：82,783 COCO 训练配对映射、约 15GB BF16 解码器。
- [Wiki BERT-L](https://huggingface.co/galilai-group/platonic-jepa-wiki-bert-l)：335M，区别论文 109M；[10M 文本视图数据](https://huggingface.co/datasets/galilai-group/platonic-views-wikipedia-10m)；[VQA 解码器](https://huggingface.co/galilai-group/platonic-decoder-vqa)；[photo search](https://huggingface.co/galilai-group/platonic-search-photo)。

[论文核对](../papers/platonic_reasoning_arxiv_2611_41696.md) · [站内节点](../../wiki/entities/paper-platonic-reasoning.md)
