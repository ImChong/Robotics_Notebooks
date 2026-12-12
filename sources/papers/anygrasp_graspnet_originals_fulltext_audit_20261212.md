# AnyGrasp 与 GraspNet-1Billion 原论文复核

> 来源归档（原文复核）

- **核对范围：** 通读 [AnyGrasp arXiv:2212.08333v2](https://arxiv.org/abs/2212.08333v2) 主文、实验与补充，以及 [GraspNet-1Billion CVPR 2020 PDF](https://openaccess.thecvf.com/content_CVPR_2020/papers/Fang_GraspNet-1Billion_A_Large-Scale_Benchmark_for_General_Object_Grasping_CVPR_2020_paper.pdf) 正文与实验；SDK 许可边界参见单独归档。
- **通读：** 已完成

- GraspNet-1Billion 共 97,280 张 RGB-D 图像、88 个物体；十亿量级是标注抓取位姿，不是真机试抓次数。
- AnyGrasp 中检测与跨帧关联是两个任务；跟踪同一候选并不能免去实际抓取前的机械臂路径碰撞和可达性检查。
