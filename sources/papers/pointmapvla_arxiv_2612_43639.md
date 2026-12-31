# PointmapVLA: Scaling Robot Learning with Robot-Centric Pointmaps
- **类型：** 论文
- **原文：** [arXiv:2612.43639v1](https://arxiv.org/abs/2612.43639v1)（2026-12-27），[全文](https://arxiv.org/html/2612.43639v1)，作者标注 ICLR 2027 接收。
- **机构：** 韩国科学技术院 KAIST AI、Holiday Robotics
- **作者：** Dongyoon Hwang、Dongjin Kim、Byungkun Lee、Kyungmin Lee、Dohyun Lee、Hojoon Lee、Minho Park、Jaegul Choo
- **项目：** https://godnpeter.github.io/PointmapVLA-projectpage/
- **代码：** https://github.com/DAVIAN-Robotics/PointmapVLA
- **权重及数据：** https://huggingface.co/collections/DAVIAN-Robotics/pointmapvla-6ad5c4aca150e48c97576ffd
- **核对范围：** arXiv v1 HTML 全文 §1–5、Tables 1–6、Fig.1–7、AI/Ethics/Reproducibility、Appendix A–E（Tables 7–24，数据、架构、协议、OOD、Longer）及项目页；代码入口单独归档，未下载权重或运行训练/真机。
- **通读：** 已完成

## 核心信息
- 机器人基座系像素对齐度量点图与 RGB 分编码，patch-wise 加法，Qwen3.5-4B 隐状态逐层条件给32层 DiT（width 1024、16 heads）；预训练 17D state/action，状态绝对、动作相对 chunk 首状态（夹爪绝对）。4 Euler 步生成 8/16 步 chunk，整块执行后重规划。
- 210,349 机器人示范（DROID 33.7K、InternData-M1 176.6K；76.33M 帧是库存而非实际训练遍历数）、10.67M 三维空间 VQA + 4.09M RGB-only。Stage1 112 robot/256 VQA；Stage2 256/112，各50K更新，共18.4M robot sample/18.4M QA draw。真实/仿真点图分别依赖标定与 stereo、sim depth；腕相机对齐残差 >20mm 时掩码。
- 100K 主模型 LIBERO 99.0%、LIBERO-Plus 92.4%、RoboCasa 78.2%；LIBERO-PRO 与 LIBERO-Plus 不混用。LIBERO 40 tasks×50，Plus 10,030×1，RoboCasa 24×50，三次评估运行平均；RoboCasa 300/task，真实 60/task、180 demos、各任务条件20试次（每模型120）。原模型真机 seen/unseen 77/48%，Pose-VLA 52/27%；去点图22/12，打乱30/17，校准扰动7°/7cm 28/17；原始深度70/42。
- Appendix E4 Longer 200K（50K+150K），RoboCasa 79.4、LIBERO 99.2、LIBERO-Plus 91.0（下降1.4点）、real 80/55。预训练提升是有条件的，不是全面上升。论文声明完整预训练管线尚未公开；第三方数据许可分别遵守。

## 对 wiki 的映射

- [PointmapVLA](../../wiki/entities/paper-pointmapvla.md)
