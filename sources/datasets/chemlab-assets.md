# ChemLab-Assets：可仿真实验设备资产数据 / Simulation-Ready Lab Instrument Assets

- **数据：** [MBZUAI/ChemLab-Assets](https://huggingface.co/datasets/MBZUAI/ChemLab-Assets/tree/3b67020dcccb22e60be3235f32b39d03da5959ab)
- **版本：** 1.5.0，2026-10-25；Hugging Face `3b67020dcccb22e60be3235f32b39d03da5959ab`
- **机构：** 穆罕默德·本·扎耶德人工智能大学（MBZUAI）
- **许可证：** 资产、契约、目录与数据 CC BY-NC 4.0；第三方材料以 `NOTICE.md` 的分项条款为准，不能继承源码的 MIT 许可。
- **核对范围：** 固定版数据卡、文件树和目录 JSON；抽查 CHEM-001 的 URDF、契约和面板 JSON。未下载整套网格或逐台运行行为模型。
- **通读：** 已完成

## 覆盖与复核

- 目录与数据预览是每台设备一行的资产索引，不是操作轨迹、图像序列或策略训练样本。数据卡的预览虽显示 `train` 一栏，203 行仍对应设备目录。一台设备的模型和定义需通过该行的相对路径到数据仓库取。
- 从固定版 `catalog/catalog.json` 复算 203 台、16 域。作者目录汇总写 119 厂商；逐项对原样 `maker` 字符串去重得 121（字段含品牌组合与长短名称），不能把字符串数当作已完成实体归并的厂商数。面板标记为触屏 58 台、文本菜单 28 台、参数轮询式面板 20 台，其余 97 台无此面板。作者另外报告 97 个面板接受过仿真机械臂按键或触屏演示，两处 97 指不同集合。
- 目录 `glb_up` 标为 Z-up 的有 186 台、Y-up 的有 17 台，显示与物理导入前应逐台核对坐标。CHEM-001 分析天平的目录标 12 个活动关节；解析其 URDF 得 8 个移动、4 个转动和 20 个固定关节。原始 XML 的 joint 元素总数不是可控制的自由度数。
- [固定版目录 JSON](https://huggingface.co/datasets/MBZUAI/ChemLab-Assets/blob/3b67020dcccb22e60be3235f32b39d03da5959ab/catalog/catalog.json) 在 Hugging Face 与 GitHub v1.5.0 字节一致，SHA-256 为 `3ac0fd91a0e34197b29f8d875f750c9ab6155b0eec1283dde270d97a52611706`。此检查仅匹配目录，不能代表所有发布文件都做了交叉哈希验证。

- **对应知识页：** [ChemLab-Assets](../../wiki/entities/chemlab-assets.md) · [GitHub 源码归档](../repos/chemlab-assets.md)
