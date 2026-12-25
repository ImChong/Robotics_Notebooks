# Panova 官方推理代码与权重

- **代码：** <https://github.com/fyting/Panova>
- **版本：** `41c2d36a3aab372ffe328e0d4eaf7087b86b84b4`（2026-12-25 核对）
- **论文：** <https://arxiv.org/abs/2612.26631v2>
- **项目页：** <https://fyting.github.io/Panova-1.0/>
- **权重：** <https://huggingface.co/buaadwxl/Panova>，HF revision `ff67819149d7e24bc7e6abdc67f97a1e9648b686`，API 列表 3,000,427,218 bytes 总文件大小，`gated=auto`；匿名 raw README 也拒绝访问。未申请授权、未下载 checkpoint。基座 `black-forest-labs/FLUX.2-klein-base-9B` 同为门控，元数据显示 FLUX Non-Commercial License；Panova 模型元数据 license=other，不能将 MIT 代码许可外推至权重、训练数据或商业用途。
- **许可：** 仓库 MIT（LICENSE 文件）
- **核对范围：** README、LICENSE、requirements、四份 YAML、shell 推理入口、`infer/panorama_t2i.py`、`infer/common.py`、`infer/edit_panorama.py`、`infer/panorama_t2i_8k.py`、Detailer 入口/协议、`panova/circular.py`、`erp_branch.py`、`detail_gate.py`、`edit.py`、strip 解码与公开 prompt sets；HF 元数据/文件树；未获门控权重与训练代码。
- **通读：** 已完成

## 发布边界与复现入口

- `scripts/infer_panova.sh` / `scripts/infer_panova_8step_opd.sh` → `infer/panorama_t2i.py`：JSONL `prompt_id,prompt,seed`，1K/2K/4K；加载 bf16 FLUX.2 Klein、主 LoRA、ERP sidecar（meta rank16/tau0.08）、可选 distill rank32；Transformer forward 包装设置球面 RoPE 与细节门控，VAE 循环宽度 padding + strip decode → PNG。
- `scripts/infer_in_out_painting.sh` → `infer/edit_panorama.py`，condition ERP + cube face/可选 mask，RGB128 未知区域；参考 latent 无噪声与随机 target 拼接、CFG4、Euler 更新、循环解码。已知区域不是硬拷贝。
- `scripts/infer_panova_8k.sh` → `infer/panorama_t2i_8k.py`，按子进程先生成 4K raw VAE latent `[1,32,256,512]`，再 Detailer 单步残差输出 `[1,32,512,1024]`，最后三条带解码；README 峰值 allocated/reserved 46.82/49.85 GB、11.73/12.29 GB、118.25/127.80 GB。原生 8K 权重仍 coming soon。
- **具体兼容性风险：** `panorama_t2i.py` 的 `--save-4k-latent` 传 `latent_save_path` 给 `Flux2KleinPipeline`；`load_flux_pipe` 直接使用官方 Diffusers 类。核对 [Diffusers main](https://github.com/huggingface/diffusers/blob/main/src/diffusers/pipelines/flux2/pipeline_flux2_klein.py) 文件 blob `2a8c9075cc918f5ed8250925c2988a278047a514` 的 `__call__` 无此参数、无 `**kwargs`；因此公开 8K 串联入口需核实作者使用的具体扩展/版本，不能认为当前上游可直接运行。独立 Detailer 接受已有 4K raw latent，不代表完整端到端通过。
- Panobench 公开 6 组 prompts（2,261 条），未开放 543 题问答、完整评估实现及百万训练集；无训练脚本。

[论文归档](../papers/panova_arxiv_2612_26631.md) · [项目页归档](../sites/panova.md) · [知识节点](../../wiki/entities/paper-panova.md)
