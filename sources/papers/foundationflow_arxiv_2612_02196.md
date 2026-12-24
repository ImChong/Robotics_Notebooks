# FoundationFlow: Simple, Direct, and Zero-Shot Scene Flow Estimation（arXiv:2612.02196）

- **论文：** <https://arxiv.org/abs/2612.02196>
- **全文：** <https://arxiv.org/pdf/2612.02196v1>（v1，2026-12-01，24 页，CC BY 4.0）
- **作者：** Tianwei Shen、Aleksandr Efitorov、Zixi Liu、Daniel Zou、Soha Pouya、Stan Birchfield、Bowen Wen、Hesam Rabeti
- **机构：** 英伟达（NVIDIA）
- **项目页：** <https://nvidia-isaac.github.io/FoundationFlow/>
- **源码：** <https://github.com/nvidia-isaac/FoundationFlow>（固定提交 62f8dfbddf5872aba05513385640edcb49d37aca）
- **模型：** <https://huggingface.co/nvidia/FoundationFlow>
- **数据：** <https://huggingface.co/datasets/nvidia/FoundationFlow-Synthetic-Dataset>
- **核对范围：** 通读 v1 PDF 第 1–24 页、§1–6、参考文献及补充 A–E、表 1–5/S1–S8 和图 1–6/S1–S9 的正文及说明；另读官网正文、发布仓 README、模型卡、模型入口和核心推理实现、公开数据卡。未获取需授权的权重与数据文件，未实际推理或复现指标。
- **通读：** 已完成

## 关键内容

- §3、补充 A：两张 RGB 与深度 D1/D2、共享内参 K；预测每像素 (du,dv,Δρ)，ρ=1/Z，回投影两个端点求度量三维位移。冻结 DINOv3 ViT-L 的第 23/17/11/4 层（0 起算）构建上下文，17/11 层与浅 CNN 构建匹配金字塔。四尺度 16/8/4/2 下分别迭代 4/5/5/6 次；每步用局部相关、深度一致性残差、鲁棒单 SE(3) 拟合得到的先验证据做 ConvGRU 增量更新。单刚体仅作为输入先验，不是输出强约束。
- §3.5、附录 A.3：最终将静态像素逆深度变化向相机运动推导值收缩（按鲁棒估计误差加权），保留明显运动像素的网络输出；只改逆深度变化，不改二维流。对沿光轴且图像位移很小的对象可能误判静止；大运动物体占满视野可使相机拟合失效。
- §4 与补充 B：训练 RGB-D 配对共 2,191,658，FFSD-Robotics 1,651,816 和 FFSD-Human 423,495 对。Isaac Sim 合成人体/机器人，人体通过网格蒙皮三角形位置追踪获得标注；机器人由连杆位姿和相机几何计算对应。训练 500k steps、batch 8、352×768 crop、8×H100、约 550 GPU 小时；冻结视觉基座不等于基座本身也仅见仿真图像。
- §5 表 2 与补充 C–D：统一 checkpoint、输入深度及评分脚本下，KITTI 与 Spring 分别 5.51%/13.71% SF 异常像素，ADT 5.77 mm、Dynamic Replica 1.48 mm、Panoptic 24.36 mm、DROID 3.26 mm EPE3D。KITTI/Spring 使用其公开训练帧，不是官方测试榜；部分基线训练过这些评测数据。DROID 61 条真实轨迹、9 实验室、外部相机 355 对；评分仅有效且移动≥2 px 的机器人像素，真值来自关节状态、标定相机与网格投影，不是物体操作成功率。约半像素的差异在作者口径下视作难以区分。
- 表 3–5：短预算数据消融 DROID EPE2D 4.279→3.129 px；去刚体证据 KITTI SF 6.43→9.68%；相机融合将共享深度的 KITTI SF 5.80→5.51%，DROID EPE3D 3.32→3.26 mm。并非每项消融都使全部域获益。图 6 原论文 RTX6000 Ada 推理约 0.55s/KITTI pair、4.11s/Spring pair，与基线同用新相关核，未计深度估计；发布实现 README 另给优化时延，不混作论文数字。附录 E 指出模糊、反光、跨帧单目深度不一致的失效案例。

## 对 wiki 的映射

- [FoundationFlow 论文实体](../../wiki/entities/paper-foundationflow.md)
- [官方项目页](../sites/foundationflow-project.md) · [固定源码](../repos/foundationflow.md) · [模型卡](../models/foundationflow.md) · [FFSD 数据卡](../datasets/foundationflow-synthetic-dataset.md)
