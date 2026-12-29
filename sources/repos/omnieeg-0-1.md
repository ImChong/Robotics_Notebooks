# Omni-Intel/OmniEEG-0.1

- **类型：** repo
- **维护者：** Omni-Intel
- **代码：** <https://github.com/Omni-Intel/OmniEEG-0.1/tree/860c335eb6804713795b92f945f65f379c8c658d>
- **项目页：** <https://omni-intel.cn/omnieeg-0.1>
- **权重：** <https://huggingface.co/omni-intel/OmniEEG-0.1>
- **许可：** LICENSE / 模型卡 CC BY-NC 4.0（非商用代码与模型，不是 OSI 认可的宽松开源许可）
- **核对日期：** 2026-12-29
- **核对范围：** 固定提交完整 README、LICENSE、pyproject.toml、omnieeg/ 的 6 个 Python 源文件（config、brain_atlas、montage、modeling、heads、init）、内置标准电极坐标与 tests/test_omnieeg.py；模型卡和配置见 [模型归档](../models/omnieeg-0-1.md)。没有官方预训练脚本、数据处理全管线或评测主程序随此仓发布。未装重型依赖/下载权重或完整执行测试。
- **通读：** 已完成

## 代码与实际入口

1. `OmniEEG.from_pretrained`（`modeling.py`）从本地或 HF/ModelScope 获取 config、model.safetensors 和 atlas 两文件；CPU 读取模型，strict load_state_dict，按需 model.to(device)。BrainAtlasForward 非 nn.Module，对象仍留 CPU。
2. `forward` 期待 [B,C,T]@200 Hz，`normalize_eeg` 在有效窗口内每通道 anchor-centered FP64 z-score 后 FP32 截断 ±15，判断 flat/nonfinite channel，100 点 patch（余数丢弃，<100 补零），结合用户 valid_lengths、channel_valid_mask。没有自动重采样。
3. `encode_layout` 接电极名字或 3D 米制坐标，标准 10-05/10-20、旧名/双极映射（两点中点，非实际两个 lead fields 相减）；根据模板距离选择 MNE head→MRI 或直接 MRI。头皮模板 3mm 外投影；8 邻点、sigma 0.02m、0.2mm exact hit；从三分量 signed gain 插值，经每 ROI 能量均值开方与 per-electrode 最大值归一化获得 166D 灵敏度先验。默认 template_car，可选 layout_car。
4. `BrainAtlasSpatialEncoder` 几何 MLP + 166D 先验线性嵌入与 0.1 残差融合；加按实际 patch_seconds 的正弦时间位置。22 层 Pre-LN Transformer，native SDPA、16 heads、1024 宽、MLP ratio=4，非因果 mask 只屏蔽无效 tokens；按指定 layer 读出，默认 21。得到 [B,C,H,D] 与 [B,C,H] mask，invalid tokens 清零，可用 extract_features mask mean→[B,D]。
5. `heads.py` 的 PatchFlattenHead 固定 C,H,D，FP32 projection；AttentivePoolHead learned query 支持可变 C,H 与 mask。仅参考读出头结构，无已训练任务头权重。

## 静态与数据核验

- 7 个源代码/测试文件 AST 成功解析，未执行 PyTorch tests（当前环境未安装 torch、safetensors，不占用磁盘下载）。
- 固定 HF config 的 n_rois=166 与 atlas metadata 的 166 个 ID、名称和源码常量一致（范围 1–170 排除 35、36、81、82）；真实 template tensor 未下载，仅 API 元数据/文件大小核对。
- 4 s/200 Hz/19 导输入按源码形状推导：[2,19,800]→[2,19,8,1024]；此为接口公式，不是实际数值推理。

## 对 wiki 的映射

- [OmniEEG-0.1](../../wiki/entities/omnieeg-0-1.md)
