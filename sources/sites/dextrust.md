# DexTrust 官方项目页

> 来源归档（site）

- **项目：** DexTrust — Learning Dexterous Manipulation from Noisy Hand-Object Estimates in Monocular Videos
- **类型：** site
- **地址：** <https://haoxuanxu1024.github.io/DexTrust/>
- **论文：** <https://arxiv.org/abs/2612.40788v1>；[论文归档](../papers/dextrust_arxiv_2612_40788.md)
- **站点仓库（非算法源码）：** <https://github.com/HaoxuanXU1024/DexTrust>（gh-pages）
- **核对日期：** 2026-12-27
- **核对范围：** 项目页公开 HTML 全文，method、互动 demo、三种仿真手、结果表、真机任务、引用及资源区；GitHub 仓库 gh-pages 文件列表与 README，并用 git ls-remote 核对 ref。未运行网页 3D 动画或观看全部视频。
- **通读：** 已完成

## 开放情况

- 公开网页展示方法、接触门控动画（网页说明是根据 Wuji 官方几何运动学绘制的示意，偏移被放大 2 倍）、录制的仿真 rollout 和 10 个真机任务的配对视频入口，非在线物理仿真或实机控制。
- Code 链接指向作者 DexTrust 仓库，核实可见 gh-pages（84f3411d3b83e21601f631d3c3a7632a222c7e6f）：README 说明静态站点由 index.html、CSS、three.js、视频和图组成，主页图表数值来自论文。git fetch refs/heads/main 返回找不到分支。当前未见 PPO 算法、训练入口、测试/真机部署、策略权重，也无复现实验所需 CAD、视频与标定包的专属下载链接；网页组件许可证不自动覆盖研究算法。
- 网页 arXiv JS 变量仍为空，但正文独立 arXiv v1 可访问，此处引用实测论文链接。

## 对 wiki 的映射

- [DexTrust](../../wiki/entities/paper-dextrust.md)
