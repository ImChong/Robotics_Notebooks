# ImplicitRDP（代码仓）

> 来源归档（ingest；依据官方项目页与仓库入口）

- **类型：** repo / research-code
- **官方仓库：** <https://github.com/Chen-Wendi/ImplicitRDP>
- **论文：** <https://arxiv.org/abs/2512.10946>
- **项目主页：** <https://implicit-rdp.github.io/>
- **入库日期：** 2026-10-05
- **一句话说明：** ImplicitRDP 配套研究代码，用于端到端视觉–力结构化慢快扩散策略复现。

## 公开边界

- 作者项目主页链接到此仓库，且公告代码已公开。
- 安装、数据格式、机器人平台、权重、许可证与复现状态以仓库当前 README、LICENSE 和 release 为准。
- 本归档不推断其对任意机器人或力传感器开箱即用。

## Wiki 映射

- [ImplicitRDP 实体页](../../wiki/entities/paper-implicitrdp-visual-force-diffusion-policy.md)
- [项目页归档](../sites/implicit-rdp-github-io.md)
- [论文来源归档](../papers/implicitrdp_arxiv_2512_10946.md)

## ImplicitRDP：端到端视觉–力扩散策略 的运行入口核对

- **核查日期：** 2026-12-08
- **提交与文件：** [`Chen-Wendi/ImplicitRDP@ec03623b`](https://github.com/Chen-Wendi/ImplicitRDP/tree/ec03623bd5965435a53f6bcf1a2e857e2dff688a) 的 [`train.py`](https://github.com/Chen-Wendi/ImplicitRDP/blob/ec03623bd5965435a53f6bcf1a2e857e2dff688a/train.py)、[`ImplicitRDP/workspace/train_diffusion_transformer_image_workspace.py`](https://github.com/Chen-Wendi/ImplicitRDP/blob/ec03623bd5965435a53f6bcf1a2e857e2dff688a/ImplicitRDP/workspace/train_diffusion_transformer_image_workspace.py)
- **范围：** 该训练入口按任务配置构建图像、动作和力数据。真机控制节点独立启动。
- **对应条目：** [ImplicitRDP：端到端视觉–力扩散策略](../../wiki/entities/paper-implicitrdp-visual-force-diffusion-policy.md)
- 论文：[implicitrdp_arxiv_2512_10946](../papers/implicitrdp_arxiv_2512_10946.md)。
