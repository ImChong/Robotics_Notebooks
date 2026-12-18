# Grounding Dexterous World Action Models in Physical Representations

- **作者／维护者：** Chaojian Shi、Xulan Qiu 等
- **原文：** https://arxiv.org/html/2612.24998v2
- **核对范围：** arXiv v2 HTML 正文 §§1–5、局限、附录 A–E（几何数据构造、训练、评测基线及扩展分析）
- **通读：** 已完成

## 阅读记录

- 仿真用重放渲染的米制深度；真机以头部红外双目估计深度。训练引入三项一致性目标并不等同于运行时触觉闭环。

- 方法：联合预测未来视频及手物三维点流；以手部拓扑和正运动学连接关节动作。
- 结果：22 项仿真及六项真机灵巧操作，相对最强受测对照平均成功率分别提高 5.6 和 16.7 个百分点。
- 适用边界：作用链加入了物理结构，但未证明跨任意手型的接触稳定或夹持安全。

[独立详情](../../wiki/entities/paper-sage-dexman.md)

- [作者项目页](https://sage-physicalai.github.io/sage-dexman.github.io/) · [仓库快照](https://github.com/Sage-PhysicalAI/Sage-DexMan/tree/456068b1174cf3a0b343469606075129ac6ea10a)。
