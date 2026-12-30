# Code2World2Action: Code-Guided World Action Models

- **原文：** [arXiv:2612.42338v1](https://arxiv.org/abs/2612.42338v1) · [PDF](https://arxiv.org/pdf/2612.42338v1) · [项目](https://bwr-hhh.github.io/Coding-WAM/)
- **作者：** Wenrui Bao、Xinxin Liu、Bin Ren、Yunhao Ge、Yuzhang Shang（UCF、EPFL、Dream Labs）。HTML 显示匿名作者；PDF 元数据和官方 README/项目署名相符。
- **通读：** 已完成
- **核对范围：** 17页PDF/HTML主文 §1–5、附录A–C、表1–5、图1–7说明及参考文献；官方 README、LICENSE、评测补丁与脚本、HF 模型及数据卡和固定版本清单。未逐帧观看所有项目视频。
- **代码：** [固定提交](https://github.com/BWR-hhh/Coding-WAM/tree/6a372eb912a2a3471dd4721ea2ee7dca7756ec65)，Apache-2.0。
- **模型：** [固定 HF](https://huggingface.co/ruirui4/Coding-WAM/tree/ea4bb2a40645c1a2a9302fc01f64def6f3ce0d96)，非 gated，44文件合计74,129,486,471 bytes。两个 RoboTwin 模型，不含真机微调。
- **数据：** [固定 HF](https://huggingface.co/datasets/ruirui4/Coding-WAM/tree/2c26fc25109cef8b585e934198dbc652c26e25bc)，非 gated，290文件，134,439,392 bytes；7个种子表逐项一致、每组20个种子，140视频及140 latent 路径逐项存在；未下载权重和视频验证所有校验和。仅测试用孪生视频，不是原始训练演示。
- **验证：** 2 Python AST，bash -n，原始 make_ref_map.py 与 summarize.read_task 三项合成 CPU 断言（140映射、缺 latent 拒绝、按种子汇总）。未运行仿真或真机。版本源只开放 Zero-WAM 下游评测。
 
## 源码入口

- [评测补丁](https://github.com/BWR-hhh/Coding-WAM/blob/6a372eb912a2a3471dd4721ea2ee7dca7756ec65/patches/zero_wam_eval.patch)：固定场景、空文本与注意力兼容。
- [run_eval.sh](https://github.com/BWR-hhh/Coding-WAM/blob/6a372eb912a2a3471dd4721ea2ee7dca7756ec65/scripts/run_eval.sh)：启动服务、两个100回合 chunk，保留不完整目录后重跑。
- [make_ref_map.py](https://github.com/BWR-hhh/Coding-WAM/blob/6a372eb912a2a3471dd4721ea2ee7dca7756ec65/scripts/make_ref_map.py)：task@seed→视频/latent，无通用回退。
- [summarize.py](https://github.com/BWR-hhh/Coding-WAM/blob/6a372eb912a2a3471dd4721ea2ee7dca7756ec65/scripts/summarize.py)：按种子成功率与标准误，记录不完整结果；不完整警告不必然排除统计。
- 未看到 ImagineKit、感知/生成代码或真机执行源；授权仅对应发布物。

## 知识映射

- [Coding-WAM](../../wiki/entities/paper-coding-wam.md)
