# Optimising Artificial Neural Network topologies using Genetic Algorithms with very small populations

> 来源归档（paper，待全文核读）

- **作者：** Shanti Zmuschi、Eugen Nicolae Croitoru
- **机构：** 罗马尼亚雅西亚历山德鲁·约安·库扎大学计算机科学学院（Faculty of Computer Science, Alexandru Ioan Cuza University of Iasi）
- **会议：** 2023 25th International Symposium on Symbolic and Numeric Algorithms for Scientific Computing (SYNASC)，2023-09-11–14，Nancy, France，pp. 170–177；IEEE Xplore 上线 2024-05-10。
- **DOI：** <https://doi.org/10.1109/SYNASC61333.2023.00030>
- **原文入口：** <https://ieeexplore.ieee.org/document/10522708>
- **会议作者摘要：** <https://easychair.org/smart-program/SYNASC2023/2023-09-13.html>
- **作者导师成果页：** <https://profs.info.uaic.ro/eugen.croitoru/teaching/adv/>
- **元数据：** <https://api.crossref.org/works/10.1109/SYNASC61333.2023.00030>
- **核对日期：** 2026-12-31
- **核对范围：** IEEE 出版者页面公开摘要、引言首句及章节目录，官方会议作者摘要全文（与 IEEE 一致），Crossref 出版记录、作者导师成果页。浏览器明确显示 PDF 无访问权限、正文需登录；OpenAlex 为 closed，Unpaywall 无开放位置。无权访问第 I 节余下正文、II–V 节及结论、图表、详细参数和参考文献，尚未找到开放作者全文。
- **通读：** 未完成

## 可核实摘录与 Wiki 映射

以下为公开作者摘要的中文提炼，不是全文结论：

1. 岛模型模因算法用进化选择网络层的类别、数量与尺寸，反向传播更新权重；变长层列表和分层定制遗传算子限制可达结构。映射：[遗传算法](../../wiki/methods/genetic-algorithm.md)。
2. MNIST 分类中，125 个个体（5×25）为给出的较大配置；100 个（10×10）得最佳报告精度 96–97%。小到 2 个个体的 GA 经过 680 次适应度评价，最好也能达到 96–97%，但平均精度区间只有 92–95%。映射：[论文节点](../../wiki/entities/paper-small-population-ga-ann-topology.md)。
3. 适应度评估次数不等于梯度步数、训练耗时或 FLOPs；没有全文不能对齐预算、数据划分、训练细节、重复种子及统计量。映射：[模型架构路线](../../roadmap/depth-model-architecture.md)。

## 开放与缺项

未检索到可确认属于本论文的官方源码、权重或开放全文。未确认不等同于作者明确宣布闭源。等待合法全文补齐后再更新方法图、实验与复现入口；不以摘要冒充正文，不上传受限 PDF。
