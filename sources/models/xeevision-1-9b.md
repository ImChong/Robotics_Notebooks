# XeeAGI / XeeVision-1-9B 官方模型卡

- **机构：** 晰见科技（PrimeVision / XeeAGI）
- **组织：** <https://huggingface.co/XeeAGI>
- **模型卡：** <https://huggingface.co/XeeAGI/XeeVision-1-9B>
- **固定 revision：** [5cf5f5846199d22e442b568ce8cca1f485bd9161](https://huggingface.co/XeeAGI/XeeVision-1-9B/tree/5cf5f5846199d22e442b568ce8cca1f485bd9161)，2026-12-30 13:31:20 UTC
- **核对范围：** 官方 HF API 模型/数据集/Space 列表，完整 README 英文/中文、DEMOS 英文/中文及全24场景分项计数；模型卡图表说明，未逐视频观看，未取得技术报告或权重/推理实现。
- **通读：** 已完成
- **开放状态：** HF 组织唯一模型条目、无数据集或 Space；67 文件条目，285,252,836 bytes 存储为文档和 demo 媒体，未见权重、推理代码、config；官方明示三者（权重、推理代码、报告）coming soon。模型卡 CC BY-NC 4.0，未来权重/代码许可尚未发布。

## 机制与作者自报

Qwen3.5-9B 初始化，重置3×3 merger；编码前按空间细节、跨帧变化非均匀采样，选区重采样为48×48 tile，patch中心与间距保留位置/尺度；一套27层 ViT + 32层 hybrid attention language backbone。卡称双尺度训练可零样本四尺度，支持标准 dense ops；没有代码或权重无法独立验证。

12项视频、6项高分辨率图像曲线为同 checkpoint 稀疏/稠密对照；单 H200、BF16 vLLM、prefix caching off、128帧4K，预先准备视觉输入至首 token 35.5→4.5s（4×token压缩，7.9×骨干加速），8×、16×压缩作者报告18.6×、40.9×；非采集至动作时延。

## 独立算术复核

从固定 DEMOS_CN.md 24 场景分项相位计数区间直接解析并求和：4K 1/80→72/80，24–30fps 16/77→71/77，60fps 8/60→53/60；对应官方汇总的1.3→90.0%、20.8→92.2%、13.3→88.3%。比较同时改变模型及输入采样，不能归因于单因素；未运行模型、未复现图表速度。

- [wiki 实体](../../wiki/entities/xeevision-1-9b.md)

## 2026-12-31 18:19 复核

组织 API 仍仅有 XeeVision-1-9B，dataset 与 Space 列表均空；最新固定 [747d36c451fa2e9ad0ecce6367ae376a08a99f75](https://huggingface.co/XeeAGI/XeeVision-1-9B/tree/747d36c451fa2e9ad0ecce6367ae376a08a99f75)（06:39 UTC），仍67个文件、285,252,836 bytes，未见新增权重、配置、推理代码或技术报告。对两个版本完整四份文本逐行 diff：README.md 删除8行60fps演示区、DEMOS.md 删除48行4场景（256→208行）；README_CN.md 和 DEMOS_CN.md 字节一致。历史24场景的计数仍由固定原文支持；英文最新正文实际展示20场景但标题/总述仍称24，中文仍24。官方未解释原因，不能推断数据撤回或评测结果变化。其他发布计划不等于已开源。

- [最新英文 DEMOS](https://huggingface.co/XeeAGI/XeeVision-1-9B/blob/747d36c451fa2e9ad0ecce6367ae376a08a99f75/DEMOS.md) · [最新中文 DEMOS](https://huggingface.co/XeeAGI/XeeVision-1-9B/blob/747d36c451fa2e9ad0ecce6367ae376a08a99f75/DEMOS_CN.md)
