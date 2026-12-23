# Martel: A Persistent 3D World Generator

- **类型：** 技术报告 / arXiv 预印本
- **原文：** [World Labs PDF（261221）](https://wlt-ai-cdn.art/martel/assets/tech-report/261221/martel.pdf) · [arXiv:2612.35454v1](https://arxiv.org/abs/2612.35454v1)
- **版本：** 项目页发布日期 2026-12-21。官方 PDF 共 31 页，已与同日提交的 arXiv v1 核对署名、方法与结果。arXiv 列出的 DOI 为 `10.48550/arXiv.2612.35454`，条目标注注册待处理。
- **机构：** 世界实验室（World Labs）、Mainframe Industries
- **作者：** Martel Team。核心贡献者为 Zixuan Huang、Shreya Sharma、Mandy Xia、Paul Zhang。贡献者为 Jerry Chen、Nikunj Gupta、Eetu Martola（Mainframe Industries）、Chongjie Ye。科研领导为 Li Fei-Fei、Justin Johnson。其余报告署名成员隶属 World Labs。博客制作成员在报告致谢中另列。
- **核对范围：** 报告正文 §§1–9、图 1–12、附录 A.1–A.4 的架构、训练、分词和场景合并细节、附录 B 的补充结果。官网 PDF 为主读版本。
- **通读：** 已完成
- **论文许可：** [arXiv 非独占分发许可](https://arxiv.org/licenses/nonexclusive-distrib/1.0/license.html)，适用于预印本分发。按链接引用原文。
- **项目页：** [World Labs 官方博客归档](../sites/martel.md)
- **代码与数据：** [公开资源核查](../repos/martel.md)

## 核心摘录

1. §§3–5：网格表面与带位姿 RGB-D 的融合表面都转换为重力对齐、以米为单位的截断无符号距离场。几何预训练目标约含 5 × 10¹¹ 个 3D 潜变量 token。三个约 14B 的扩散 Transformer 分别生成几何、材质和高斯。
2. §§6–7、附录 A：后训练适配 80 m 布局、地图条件和已知区域外推。室外网格分支将布局裁成相互重叠的 10 m 细节块，联合去噪后提取网格和烘焙材质。高斯分支直接利用布局的表面占用单元。
3. §§8–9、附录 B：图 6–9 展示单块、新视角、80 m 场景与重光照。图 10–12 展示地图编辑、360 m × 360 m 布局外推及室内生成。图 4 是对同一潜变量使用不同解码器的视觉比较。远离输入视野或重度遮挡处噪声较多，公开结果以定性展示为主。

对 wiki 的映射：[Martel 论文实体](../../wiki/entities/paper-martel.md)。
