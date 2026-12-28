# Seasoned Place benchmark 与 Preseasoned-SLAM 源码

## 评测代码

- https://github.com/JeonghwaHeo/seasoned-place
- 固定提交：95d845d8a9071c6b4f9a905102d7879b4dd62ef5，MIT（实际 LICENSE）；GitHub tree 318 条目，包含五类 task、config、评测集、ORB-SLAM3预计算轨迹及 metric，不是网站模板。
- **核对范围：** 2026-12-28 读取固定提交 README、evaluation/README、scripts/build.py、validate.py、evaluate.py、ST2/ST3 evaluation、receptacle_accuracy.py/event_metrics.py、CT/ST 集定义。真实按 entrypoint 读取 cfg，GroundTruthBuilder GPU 构造 scoring ground truth，再 validate_outputs 校验输出；run_evaluation CPU 评分使用缺失预测回退规则，保存 score 和逐 session/pair JSONL。
- 轻量测试：从固定提交取出原始 ST2/ST3 metric 函数，本地运行4组断言均通过（ST3 集合忽略顺序/重复、空答为0、首项单独判定；ST2 缺失预测保留上一 visit 状态）。未生成 GPU 真值、运行全部42/75对或训练基线。
- 复现条件：Python≥3.10、numpy/scipy/PyYAML/openpyxl/Pillow，构建 scoring GT 需 NVIDIA Warp + NVIDIA GPU；评估 CPU。README 给 443GB benchmark 下载 + 解压流程；需独立大磁盘，先小样本验证输出规范。

## 参考系统代码

- https://github.com/tentothepowerof3/preseasoned_slam
- 固定提交：bf5fea7100b396746b83454b978d8ae23132c5f1，MIT（实际 LICENSE）。README 明确是生成论文 CT1/2 结果的代码，包含真实模块、configs、脚本。
- **核对范围：** 2026-12-28 读取根 README、semantic_slam/README、cross_session_matcher/README、semantic_slam/scripts/run_semantic_slam.py、semantic_slam_modules/semantic_slam.py/online.py/offline.py 入口与主要符号、权重下载脚本、cross_session_matcher/scripts/prepare_sessions.py、run_matching.py、export_outputs.py。未执行 GPU 模型或评测。
- 真实执行路径：SLAM CLI load_config → Capture → RunRecorder → SemanticSLAM.build → slam.run 在线/离线 → process_frame（感知/pose/association/keyframe）→ finish_session；输出 map.ply、map/、trajectory_corrected.txt、labels/、observations/。CT2 的 prepare_sessions.py 使用 DINOv3 CUDA encoder 和 stored frame、corrected camera poses 输出每 session .npz；run_matching.py worker 创建 PreparedSession 并调用 match_session_pair，生成 A__B.json 及色彩对应地图；export_outputs.py 读 CT pair set 调 export_run、write_correspondences 写 benchmark 结构。eval 两仓用相同输入/输出格式衔接。
- 安装：Linux/Python3.11/CUDA；作者在 Ubuntu22.04 + RTX A5000 24GB 测试；SLAM 12–18GB 显存、匹配≤5GB；单 pair worker约4GB。仓库有权重下载入口（YOLOE、MobileCLIP2、DeDoDe、SigLIP2等），DINOv3 ViT-S+ 文件需申请访问；首次运行下载 SigLIP2 text encoder 和 DINOv3 ViT-L。权重未下载；不承诺8GB RTX3070或完整离线无依赖运行。
- 许可证：仓库 MIT；YOLOE/Ultralytics AGPL-3.0、MobileCLIP2 Apple 模型条款、DINOv3 License、DeDoDe MIT、SigLIP2 Apache-2.0，须分别核查。项目只提供 CT 建图/匹配参考实现与五任务评测，不能把评测脚本当成熟 ST 机器人策略。

- [原文](../papers/seasoned-place-arxiv-2612-41439.md) · [数据](../datasets/seasoned-place.md) · [项目页](../sites/seasoned-place.md)
