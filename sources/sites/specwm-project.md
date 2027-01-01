# SpecWM 官方项目与公开资产核查

- **项目：** https://mair-lab-hust.github.io/SpecWM/
- **项目站仓库（不是推理实现）：** https://github.com/MAIR-Lab-HUST/SpecWM
- **核查提交：** [4d2fbf64](https://github.com/MAIR-Lab-HUST/SpecWM/tree/4d2fbf64c07f8f8bbac4840d68418af20fcc09aa)
- **机构作者：** MAIR Lab @ HUST × Tencent；通讯作者 Zhiyuan Ma，与论文署名一致；[Chenyu Zhu 的作者研究条目](https://chael-chael.github.io/publications/li2026specwm/)
- **论文：** [arXiv:2611.26211v1](https://arxiv.org/abs/2611.26211v1) · [原文归档](../papers/specwm-arxiv-2611-26211.md)
- **核对范围：** 2027-01-01 核对官方站可访问的全部文字、README、GitHub 完整文件树/发布/tag 元数据；项目站有 10 个示例视频、11 组四方法生成画面对照和 PDF 图件，仅核对公开入口和文字，不逐帧声称检验生成结果。
- **通读：** 已完成

项目站明确写明 Code coming soon。完整仓库树只有站点 HTML/CSS、JS、字体、对照图片/PDF、视频、README 和部署工作流；无 SpecWM 推理代码、LongSpecBench 数据包、模型检查点、整体 LICENSE、GitHub Releases 或 tags。HF 的 SpecWM 模型、数据集、Spaces 名称检索无匹配项；未发现补充材料公开下载链接。其他名字相同的项目（例如 7peng/SpecWM 的 spectral JEPA world model）与本论文不是同一研究，不收录为实现。

## 可作为上游的已公开模型（不等于 SpecWM 已开源）

- [LingBot-World-v2 GitHub](https://github.com/Robbyant/lingbot-world-v2)（[1.3B causal-fast](https://huggingface.co/robbyant/lingbot-world-v2-1.3b-causal-fast)、[14B causal-fast](https://huggingface.co/robbyant/lingbot-world-v2-14b-causal-fast)）：官方 README 公开推理入口和模型权重，代码项目许可 CC BY-NC-SA 4.0。
- [Hy-Nomas GitHub](https://github.com/Tencent-Hunyuan/Hy-Nomas)（[官方权重](https://huggingface.co/tencent/Hy-Nomas)）：基座训练/推理、蒸馏 4/6/8-step 公开；官方 LICENSE 对 Tencent 自有部分采用 Apache-2.0，第三方组件按各自许可。并不意味着 SpecWM 专用调度和 LongSpecBench 已发布。
- SpecWM 采取免训练推理过程，作者未在上述 SpecWM 站点仓库发布专用实现；不要把另一个项目的同名仓库、上游模型权重或项目 JS 展示代码当作论文实现。

- **沉淀到 wiki：** [SpecWM](../../wiki/entities/paper-specwm.md)
