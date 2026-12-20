# Spider-Web Inspired Soft Sensor Designs for Robust Information Transfer

- **类型：** 论文
- **作者：** Sudong Lee、S M Hadi Sadati、Antonia Georgopoulou、Helmut Hauser、Fritz Vollrath、Josie Hughes
- **机构：** EPFL、Queen Mary University of London、Max Planck Institute for Intelligent Systems、University of Bristol、University of Oxford
- **出版：** Advanced Science，2026-12-04，e78928，正式发表版
- **原文：** [Wiley / DOI](https://doi.org/10.1002/advs.78928) · [PubMed Central](https://pmc.ncbi.nlm.nih.gov/articles/PMC13835361/) · [EPFL 机构存档](https://infoscience.epfl.ch/entities/publication/08ea39f5-31fd-4bea-8665-1b921302579b)
- **补充材料：** [Wiley Supporting Information](https://advanced.onlinelibrary.wiley.com/doi/10.1002/advs.78928#support-information-section)
- **核对范围：** 正式版摘要、正文 §§1–4.7.4、图 1–10 图注、脚注与数据声明；补充 PDF 11 页（Note S1–S6、表 S1–S2、图 S1–S14 与视频说明）；核对 Video S1 的曲面皮肤、微凝胶与仿真三段；静态查看补充文档指向的作者仓库。
- **通读：** 已完成

- **配套代码：** [作者仓库及固定版本核对](../repos/spiderweb-sensor.md)

## 核对记录

1. 物理实验以电极对电阻变化为输入，七电极 21 对；指尖例外为五电极。分类与回归共享同一类时序表示，但指标不同。
2. 扰动位置和断丝用于检验泛化；在小型指尖上分类的是分区，不是连续坐标。水凝胶为额外材料的概念验证。
3. 仿真对优化网的耐损趋势未完全转移到实物。作者明确指出激励、读出和损伤协议不完全一致；正文脚注 6 将仿真代码入口指向补充文档，而非正文中的 OpenSCAD、ur_rtde 或 PyTorch 链接。

**对 wiki 的映射：** [独立论文节点](../../wiki/entities/paper-spider-web-soft-sensors.md)
