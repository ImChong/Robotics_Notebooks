# Roll-JEPA 官方项目主页

> 来源归档（site）

- **标题：** Roll-JEPA — Compressing the World Without Losing Control
- **类型：** site
- **链接：** <https://teee000.github.io/Roll-JEPA/>
- **arXiv：** <https://arxiv.org/abs/2612.37438>
- **代码：** <https://github.com/teee000/Roll-JEPA>
- **数据集／渲染工具：** <https://modelscope.cn/models/yangfan97/roll_jepa_libero/files>
- **机构：** 天津大学（Tianjin University）· 香港科技大学（HKUST）· 深圳理工大学（SUAT）
- **联系邮箱：** Fan Yang (`eeyf@tju.edu.cn`) · Yuting Su (`ytsu@tju.edu.cn`) · Peiguang Jing (`pgjing@tju.edu.cn`)
- **入库日期：** 2026-12-24
- **核对范围：** 完整读取项目主页 HTML 与 `main.js` 内嵌结果数据，核对 Overview / Efficiency / Inspiration / Method / Results / Real robot / Demos / Attention / Analysis / Footer 全部区块与外部链接。
- **通读：** 已完成
- **沉淀到 wiki：** [Roll-JEPA 统一论文实体](../../wiki/entities/paper-roll-jepa.md)

## 开源状态核查（步骤 2.5）

- **部分开源（截至 2026-12-24）：**
  - **已公开：** GitHub 仓库 `teee000/Roll-JEPA` 已发布 **LIBERO base**（无增强 ResNet-18）的完整训练、单进程/并行评测、配置 YAML 与统计脚本；ModelScope `yangfan97/roll_jepa_libero` 已公开 LIBERO 基准参考代码、4 个套件原始演示包与渲染转换工具包（`libero_render_support.zip`）。
  - **未公开／计划发布：**
    - **预训练/微调模型权重（checkpoints）**：项目页与 ModelScope 仅提供数据与渲染包，未发布任何 `.pt` 模型权重。
    - **增强配方与 LIBERO-Plus 评测器**：`Roll-JEPA + Aug.`（LIBERO 97.3% / LIBERO-Plus 86.1%）的增强训练与 LIBERO-Plus 评测脚本不在当前发布范围内。
    - **其他基准与真机代码**：RoboTwin 2.0、DexJoCo、Meta-World MT50 在仓库 README 均标注 `Code release planned`；AgileX PiPER 真机代码未见公开。
    - **许可证**：仓库根目录未见 `LICENSE` 文件。

## 主页亮点与补充信息

- **生物启发：** 引述蜻蜓视觉通路中 8 对目标选择性下行神经元（Gonzalez-Bellido et al., PNAS; Mischiati et al., Nature）作为压缩表征的直觉来源。
- **推理与显存指标：** LIBERO 推理移除训练期预测器与动作投影后剩 **19.88M 参数**，单次前向预测 16 个动作约 **4 ms**；RoboTwin 2.0（26M，27,500 示范）单张 RTX 5090 约 23 小时、训练显存 **10.9 GB**。
- **注意力可视化：** 主页提供 RoboTwin 2.0 全部 50 个任务第 1–4 层平均注意力图对照。
- **数字一致性：** 主页 `main.js` 中 RoboTwin 2.0 为 **86.3% / 83.7%**（Clean / Randomized），与论文 Table 3、Table 14 及仓库 README 一致，而与 arXiv 摘要 `83.2%` 存在笔误差异。

## 交叉链接

- [论文原文归档](../papers/roll_jepa_arxiv_2612_37438.md)
- [官方源码归档](../repos/roll-jepa.md)
- [Roll-JEPA 统一论文实体](../../wiki/entities/paper-roll-jepa.md)
