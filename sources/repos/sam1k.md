# FudanCVL/SAM1K：冻结分割模型的千对象推理 | Thousand-Object Tracking with Frozen Segmentation Models

- **仓库：** [FudanCVL/SAM1K](https://github.com/FudanCVL/SAM1K)
- **核对版本：** [3486a2c](https://github.com/FudanCVL/SAM1K/tree/3486a2c2c9d6295cbe7fa9ae49e29fa1f93f59a8)
- **许可：** 代码 Apache-2.0；MOSE1K CC BY-NC-SA 4.0；SAM 2.1、SAM 3 检查点与外部渲染资产各自遵循上游许可。
- **配套：** [论文归档](../papers/sam1k_arxiv_2612_01656.md) · [项目页](https://fudancvl.github.io/robotics/sam1k/) · [数据](https://huggingface.co/datasets/FudanCVL/MOSE1K)。
- **开放范围：** 推理、评测、压力片段制作与 Blender 数据生成代码；不需要、也不提供 SAM1K 自有训练权重。README 推荐上游 SAM 2 `c2ec8e1`、SAM 3 `bfbed07`，按不同 PyTorch 环境装配。
- **验证：** `python -m compileall -q sam1k scripts tools demo.py` 通过；未执行 GPU、下载模型或跑基准。

| 入口 | 核对职责 |
|---|---|
| `demo.py`、`sam1k/api.py` | 加载基础权重，读首帧掩码或点提示，按帧输出 ID 标签图或独立对象的低分辨率 logits。 |
| `sam1k/sam2_window.py`、`sam1k/sam3_window.py` | 共享图像特征和背景记忆，依窗口组解码、合并并更新对象专属记忆。 |
| `scripts/evaluate.py` | `run` 使用对象 logits 计算 J&F 并保存标签图；`summarize` 另算可见帧 IoU、身份一致和缺失目标虚假掩码指标。 |
| `docs/DATA.md`、`tools/mose1k/` | 合成数据生成、首帧目标清单、嵌套压力测试片段；JPEG 帧和 uint16 PNG 对象 ID 标注。 |

- **对 wiki 的映射：** [SAM1K](../../wiki/entities/paper-sam1k.md)
