# Uspace 官方实现

- **链接：** https://github.com/H-EmbodVis/Uspace/tree/d0c01b3c0e3a0429d203169c7a4214aca7e05c14
- **许可：** 原创代码 Apache-2.0；VGGT 部件 CC BY-NC 4.0，G²VLM overlay CC BY-NC-SA 4.0。
- **核对：** README、INFERENCE、TRAINING、DATA、EVAL 文档与 THIRD_PARTY_NOTICES；核心 StreamLink、session、点云输出代码。训练索引、部分质量扫描和深度生成器未发布，不能精确重建训练采样。
- **通读：** 已完成

入口 UspacePipeline.from_pretrained → session → add_frame/finish；默认 turn 布局，plain无问答；共享流仅一个待答问题，下一题排队；独立评测流分叉恢复。发布模型LoRA已并入bf16，非论文未合并fp32逐位一致；graph路径固定容量缓冲按需重捕获约0.3s。API输出深度m、OpenCV c2w、K、状态与回答，无置信头。

14个核心Python文件AST通过；原始numpy unproject、edge_mask、voxel_downsample四个合成断言通过。官方tools/selftest_infer.py尝试启动但环境无torch，未跑完整自测、权重、GPU评测或真机。点云融合仅几何投影/去飞点，不修正相机或深度。

[知识页](../../wiki/entities/paper-uspace.md)
