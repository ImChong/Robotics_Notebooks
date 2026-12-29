# OmniEEG-0.1-Large 模型卡与公开权重

- **类型：** model
- **维护者：** Omni-Intel
- **模型：** <https://huggingface.co/omni-intel/OmniEEG-0.1/tree/c3c421514ab48bccb42bb7db9c7b5be9fdde189a>（2026-12-22 修改）
- **模型卡：** <https://huggingface.co/omni-intel/OmniEEG-0.1/blob/c3c421514ab48bccb42bb7db9c7b5be9fdde189a/README.md>
- **代码：** <https://github.com/Omni-Intel/OmniEEG-0.1>
- **项目页：** <https://omni-intel.cn/omnieeg-0.1>
- **许可：** CC BY-NC 4.0
- **核对日期：** 2026-12-29
- **核对范围：** 官方模型卡全部文字、config.json、brain_atlas_meta.json 全文；HF 公共 API 确认为 private=false、gated=false，固定 revision 的树、LFS 对象与 tensor 元数据。ModelScope 为官方声明的替代入口，但未核实同文件。未下载权重主体或运行模型。
- **通读：** 已完成

| 文件 | 公开元数据 |
|---|---|
| model.safetensors | 281,605,120 FP32 parameters；1,126,449,496 B；SHA-256 0026d3b6f6040ec5efee23f569094b45c60c0cf831a98f0f4ddef57c78f61db8 |
| brain_atlas_forward.safetensors | 257,447,650 B；SHA-256 e8cc7a7eb1fe8a8deca715d3cc160529559a210aefe93a7a02d038666e9a7c90 |
| config.json | 22 layers, d_model=1024, n_heads=16, sfreq=200, patch_size=100, n_rois=166, default_layer_idx=21 |
| brain_atlas_meta.json | 166 ordered regions，Brain_Atlas |
| README | Large encoder-only，六种容量（Nano/Tiny/Small/Medium/Base/Large）中仅本 Large 明确发布 |

合计两二进制 1,383,897,146 B（约 1.384 GB），不是显存实测；模型主干约 1.126 GB FP32，template 根据源码留 CPU，推理 activations 与临时张量另计。权重 LFS SHA 仅从公开树取得，未对下载文件重新计算。模型未含预训练 decoder 和任务读出训练权重。

## 对 wiki 的映射

- [OmniEEG-0.1](../../wiki/entities/omnieeg-0-1.md)
