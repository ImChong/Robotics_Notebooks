# MIND-EEG 官方案例与权重核对

- **项目：** https://mind.eeg.fm/
- **代码：** [OrangeP0P/mind-eeg@6b254e07](https://github.com/OrangeP0P/mind-eeg/tree/6b254e079d84ee8bebc7ff1bfe29fd0caaf289e7)
- **权重：** [OrangeJuicy/mind-eeg@dc02c9be](https://huggingface.co/OrangeJuicy/mind-eeg/tree/dc02c9be036120c66f0bcf046879004fa4ec4b32)
- **许可：** 代码 MIT，HF 四个权重 CC BY-NC 4.0；全量语料含受控临床 EEG，未开放整体数据下载。
- **核对范围：** 官方项目页、16 项 Git tree、README/LICENSE、standalone examples/inference.py、models/mind.py、encoder、coordinates、geometry、backbone、config，HF 模型卡、config 和 API 文件大小，EEG-Arena 固定配置及单实验入口。AST 静态解析；未下载权重或运行推理（本环境无 torch、safetensors）。
- **通读：** 已完成
- **核验日期：** 2026-12-29

HF 非 gated，tiny/small/base/large safetensors 分别127,131,360 / 211,948,344 / 333,671,424 / 494,803,840 B，含 encoder、pooling query、decoder、mask token；文件体积不等于纯 encoder 参数或显存。配置 200Hz、200点 patch，hidden 384/384/512/640，heads 6/6/8/10、depth 10/22/22/22。公开 standalone `MIND.from_pretrained` safe_open CPU，仅加载 encoder 与 cls_query_token（strict），传 [B,C,T] float32 EEG 与同序电极名 → resolve_geometry → tokenize 完整不重叠 1 秒 patch（余数丢弃；未知电极报错，不是任意 sensor 名可输入）→ geometry_encoder + waveform → Transformer physical-time positions；forward [B,C*patches,D]，extract_features [B,D] 默认 learned query pooling 或 mean。示例合成 [1,3,800] → [1,12,512]/[1,512] 是代码示例，不是实际硬件测试。

下游微调借用独立 EEG-Arena repo configs/mind-eeg 4 份 JSON；README 给 raw 各数据下载源及可再分发13任务 cache 约43GB；无完整预训练 corpus/训练脚本，不能从权重开放推导800k小时训练完全复现。官网动态与其他 UBM 变体同榜明确标出部分 overlap 保留、未核实全部重叠，不能混同原论文主表。

- [论文通读](../papers/mind-eeg-arxiv-2612-24072.md)
