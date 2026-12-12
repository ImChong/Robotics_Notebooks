# VAIC · SIGGRAPH Asia 2026 原文核对

- **标题：** Vision-Aided IMU Calibrator: Robust On-body IMU Calibration from a Single Video
- **作者：** Dominik Hollidt、Christian Holz；ETH Zürich 计算机科学系 SIPLAB。
- **发表：** ACM SIGGRAPH Asia 2026 Conference Papers；DOI `10.1145/3829340.3842338`。
- **原文：** [作者版 PDF（16 页）](https://static.siplab.org/papers/siggraphasia2026-vaic.pdf) · [ACM DOI](https://doi.org/10.1145/3829340.3842338) · [ETH 项目主页](https://siplab.org/projects/VAIC)
- **核对范围：** 正文 §1–7 和补充材料，包括定义、算法、运动筛选、计算时延、评测、漂移建模、下游 PIP 评测与附图。
- **通读：** 已完成

## 原文要点

- **§3–4 / 算法 1：** 同步单目图像与多个传感器的姿态、加速度。用单目人体网格合成候选点的惯性读数，对每个 IMU 和候选点拟合安装旋转。用相对旋转、法向先验和加速度对比打分，随后做全局一对一匹配与世界参考系对齐。
- **§5 / 表 1：** TotalCapture 配置为 13 个 IMU。10 / 20 / 30 秒窗口的骨段准确率为 95.5 / 95.9 / 95.0%，位置误差列为 6.0 / 5.8 / 6.2 cm，端到端顶点姿态角误差分别为 16.6° / 15.8° / 15.5°。论文 §5.1 称位置指标为 RMSE；固定源码的评估脚本实际先取每个配对的模板顶点欧氏距离，再汇总均值与样本标准差。
- **表 2–4、附录 F：** 已知 6 个传感器位置的 DS_VAIC 不是盲定位实验。作者报告 VAIC 20 秒校准的顶点姿态角误差 17.4°，N-Pose→T-Pose 为 20.5°；接入不再训练的 PIP 时，关节角误差为 21.57°，T-Pose 为 31.83°。持续校准 TIC 可接续 VAIC 初始化。
- **§6 / 附录 B、C：** 拍摄时长与计算耗时分别报告。RTX 4090 上，10 秒输入在人体网格已知后耗约 7.1 秒；包括 PromptHMR 时约 126 秒。低运动激励、对称运动、离开画面、非贴合安装及长期滑移都可能破坏假设；相机定义的世界系不等于真北参考。
