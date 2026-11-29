# Foresight Forcing: Learning Spatial Foresight for Robotic Manipulation

- **作者：** Mishuo Han、Zhixuan Liang、Zhaoyuan Wan、Wendi Chen、Jiarui Chen、Xinkai Wang、Yue Ma、Yu Zhou、Junting Chen、Yao Mu、Jun Lv、Chuan Wen、Cewu Lu
- **机构：** 上海交通大学、香港大学、上海创智学院、诺玛矩阵、复旦大学、香港科技大学、新加坡国立大学
- **版本：** arXiv:2611.30963v1，2026-11-23；预印本
- **原文：** [摘要](https://arxiv.org/abs/2611.30963) · [HTML](https://arxiv.org/html/2611.30963v1) · [PDF](https://arxiv.org/pdf/2611.30963v1)
- **项目：** [作者项目页](https://anson2333.github.io/foresight-forcing/) · [代码归档](../repos/foresight-forcing.md) · [模型归档](../models/foresight-forcing.md)
- **核对范围：** v1 主文、图 1–7、表 1–6 和附录 A–E（训练/推理可见性、逐任务结果、真机评分规则、注意力比较、基线配置）；交叉核对项目页与发布入口。未运行 GPU 推理或真机。
- **通读：** 已完成

## 对应章节和证据

- §3 和附录 A：训练用反向 Farnebäck 光流将当前图像对齐至未来图像网格，冻结 VGGT 提取对齐前后帧对的 patch 特征，以其差分监督转移查询。查询在混合 Transformer 的原生块内只做自注意力，额外 updater 读取当前视觉与语言/本体条件；动作流看不到未来帧。
- 表 2 和附录 B：RoboTwin 2.0 Full 随机与干净结果分别为 95.12% 和 94.90%，每任务每条件评 100 回合；C2R 的 77.45% 有额外增强与训练阶段，不能把相对 70.35% 的全部提升归为几何监督。
- 表 5 和附录 C：真机六项各 15 回合；四项整任务计分，两项按物件计分；85.8% 是六项的未加权平均分。工具放置失败时实验人员会放好失败物件让后续继续，不能视为整轮完全自治成功。
- 表 6：单 H200、BF16、10 步去噪、在线文本编码的中位 CUDA event 延迟；采用 CUDA Graph 时 Foresight Forcing 为 99.53 ms/16 步动作块，对照 ImageWAM 为 80.20 ms/块；不是机器人闭环周期。

- **Wiki：** [Foresight Forcing](../../wiki/entities/paper-foresight-forcing.md)
