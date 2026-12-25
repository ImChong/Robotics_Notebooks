# Litchi: A Multiscale Agentic Simulator for Physical AI

- **类型：** paper / 技术白皮书
- **机构：** 厘清智能（Litchi AI Team）
- **作者：** Wanqi Zhong、Tianyu Xin、Jiankun Zhong、Haoran Liao、Heyang Yu、Haomin Li、Mingkang Zhang、Xiaobiao Du、Jie Tan、Yiming Wang、Haotian Shen、Bo Peng、Zizhuo Wang、Weitao Xiong、Kexu Li、Zhenyi Yang、Zhenyu Yang、Jiakang Jin、Chi Wan、Liyi Luo、Yongliang Shi、Haoxi Ran、Xiaoyu Tian、Haozhe Lou、Yiming Li（arXiv 作者表）
- **发布日期：** 2026-12（白皮书 Version 1）；arXiv v1 2026-12-23 02:03:42 UTC
- **白皮书：** https://www.litchibot.com/blogs/litchiworld.pdf
- **论文：** https://arxiv.org/abs/2612.38163v1
- **PDF：** https://arxiv.org/pdf/2612.38163v1
- **项目页：** https://www.litchibot.com/world
- **代码仓库：** https://github.com/Litchi-AI/LitchiCore（公开占位，未开放求解器或训练）
- **入库日期：** 2026-12-25
- **核对范围：** 获取官方白皮书（14 页，22,502,386 bytes，SHA256 fbb9e307fa8f5ba6b7815d04d96638f1ee8ca07ff9f6a81a8714821891e198a6），通读 §1–9、图 1–10 图注与图中数值、表 1、公式 1–2、参考文献 1–102，未见独立附录；渲染核对图 4 / 10。另获取 arXiv v1 14 页（SHA256 47d7e20afabf231b2a2e83f10c70176290546c90e80e09b03a12528e62fdb18e），文本对比确认首页新增作者与站点，正文版式重排；机制与主要结果一致。文献 [93] LitchiCore 技术报告标为 under review，未找到独立全文；未逐篇精读引用文献。
- **通读：** 已完成
- **开放状态：** 项目页可读，官方公开仓库含展示素材和占位目录，核心求解器、训练环境、Harness、冻结策略权重和独立硬件验收原始记录未发布（截至入库日）。
- **对应 wiki：** [Litchi World](../../wiki/entities/paper-litchi-world.md)

## 研读要点

1. 作者提出不同交互尺度需要不同物理保真度和控制节拍，不应在城市尺度全面求解亚毫米接触。三层共享 LitchiCore：Pangea 大场景语义/路径；Agora 米级移动操作，分三级物理保真；Forge 精细接触和材料行为。
2. §3 统一任务契约把观测历史与之前控制映射为策略历史状态，再经策略得到动作、经控制转换得到设备命令。有限测量通过加权残差拟合模型参数，若模型族缺少物理机制，则需要领域专家指出原因，由编程 Agent 扩写本构关系/求解器；不可观测参数保留先验。
3. 三个搜索环：固定仿真内优化策略；中层修 simulator；外层调整 reward、算法和流程。人反馈的 rubric/critique/demonstration 判断定性行为；真实测量约束量值，冻结独立硬件试验才评价控制级迁移。日志、测量、冻结验收器不得被代理任意改写。
4. §5 按 Eulerian 场（力、热、压力、磁、光等）与 Lagrangian 物质（刚体、软体、颗粒、薄膜、纤维、流体等）组织可复用机制。例：荔枝壳与包装薄膜破裂，软固体拉面与挤出。例子展示机理方向，不是所有组合已经实现。
5. §6 按接入顺序三批各25任务，新 solver 需求17、8、6（68%、32%、24%），合计31/75新机制任务、44/75复用；七个相关任务的开发时间自报仅缩短5.2%。这是任务级计数，不是31个不同求解器，也不是性能吞吐或训练加速。留出真机：柠檬手内旋转30秒30/30、黄瓜削皮19/20、药盒条码扫描8/10；策略仿真训练，在匹配条件下冻结后验证；不代表跨尺度连贯任务已完成。

## 证据和限制

- 白皮书主张所有库组件经过人类 decision-level verification，并明确硬件 control-level verification 仅覆盖初期任务。未公开完整任务顺序、对照明细、物理残差、各任务策略网络/I/O维度、控制频率实测、原始逐次日志和失败录像。
- 表1 的 S2/S1/S0 量级引用其他机器人架构；5–10 倍物理步进是经验规则，不是 Litchi 或用户真实硬件的测量频率。三层衔接及 The Litchi Run 为设计目标。
- [网站与官方发布](../sites/litchi-world.md)；[仓库核查](../repos/litchi-ai-litchicore.md)。
