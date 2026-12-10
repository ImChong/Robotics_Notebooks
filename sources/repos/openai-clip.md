# CLIP（openai/CLIP）

- **URL：** <https://github.com/openai/CLIP>
- **组织：** openai
- **关联论文：** [clip_arxiv_2103_00020](../papers/clip_arxiv_2103_00020.md)
- **通读：** 已完成
- **核对范围：** 通读 `openai/CLIP@d05afc43` 的 `README.md` 与 `clip/clip.py`（`_MODELS` 下载校验、`_transform` 图像预处理、`load` JIT/state_dict 加载、`tokenize` BPE 编码）。

## 一句话说明

CLIP 官方推理与权重加载：图文对比编码器。

## 运行入口核对

- **提交及入口：** [`openai/CLIP@d05afc43`](https://github.com/openai/CLIP/tree/d05afc436d78f1c48dc0dbf8e5980a9d471f35f6) · [`README.md`](https://github.com/openai/CLIP/blob/d05afc436d78f1c48dc0dbf8e5980a9d471f35f6/README.md)、[`clip/clip.py`](https://github.com/openai/CLIP/blob/d05afc436d78f1c48dc0dbf8e5980a9d471f35f6/clip/clip.py)
- **核对结果：** 官方仓提供 `clip.load(name, device, jit)` 下载校验（SHA256）并构建 `build_model` 与 `_transform(input_resolution)`，配合 `clip.tokenize` 与 `model.encode_image` / `model.encode_text` 完成零样本相似度计算。

## 交叉链接

- [CLIP 论文实体](../../wiki/entities/paper-clip.md)
