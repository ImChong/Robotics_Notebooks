# Body Schema Policy：身体图式作为视动接口 / Body Schema Policy: Body as the Vision–Action Interface for Efficient Robot Loco-Manipulation

- **类型：** arXiv 预印本
- **版本与日期：** arXiv:2611.22713v1，2026-11-17 UTC
- **作者：** Lechen Zhang、Chenyuan Chen、Muxin Zhou、Zewen He、Yoshihiko Nakamura
- **机构：** 穆罕默德·本·扎耶德人工智能大学（MBZUAI）
- **原文：** [arXiv](https://arxiv.org/abs/2611.22713v1) · [PDF](https://arxiv.org/pdf/2611.22713v1) · [HTML](https://arxiv.org/html/2611.22713v1)
- **项目主页：** <https://www.lechen-zhang.com/BSP/> · [状态归档](../sites/body-schema-policy.md)
- **核对范围：** 通读 v1 公开论文全文（11 页，含 §1–6、图 1–6、表 1–4、参考文献），交叉核对作者项目页与 arXiv TeX 提交文件清单。文中若干处另指补充资料，但公开 PDF/HTML、TeX 包和项目页未附独立补充材料；未把缺失细节写成复现步骤。
- **通读：** 已完成
- **对 wiki 的映射：** [BSP 详情](../../wiki/entities/paper-body-schema-policy.md)

## 全文要点

1. §1–2 对照不显式区分身体部位的视觉动作模型和已有身体形态先验路线。BSP 在高层策略内把形态约束放到特征传播与读图接口中，而非将运动学生成的笛卡尔目标当作唯一动作接口。
2. §3.1–3.3 给出有根运动学树、树内关节目标与树外控制指令的定义。每个去噪步从动作假设、本体状态和步号重建关节、连杆与全局 token。螺旋算子从父连杆向子连杆传递特征，参数在潜空间学习；交叉注意力用关节和全局查询读 DINOv2 图像 patch。不要把潜空间螺旋量解释为物理标定值。
3. §3.4–3.5 让每个动作坐标有各自条件，但共享时序 Conv1D 解码器，训练预测 DDPM 加噪时注入的噪声。部署前向冻结视觉观测对应的 K/V，并重放捕获的 CUDA Graph；消融与运行时优化不能从整体时延中分离。
4. §4 的主比较是 SIMPLE 仿真 G1 九任务，BSP 221/270、Ψ₀ 220/270、Diffusion Policy 111/270；L2 改变物体与机器人位姿，BSP 为 71/90。Fetch 三项仿真另有三种子；G1 真机每项 15 条示教和 10 次测试，BSP 推车与脚踏开桶投放均 8/10。仿真与真机用不同执行器和 GPU；这些不是跨本体零样本测试。
5. §4.3 三任务单种子模块消融中，完整版 75/90；图像条件改为 DINOv2 pooled vector 后 60/90。§4.4 在训练帧研究去噪收敛，而图像敏感度与 patch 遮挡测试分析读图分工；它们不等于真机动作角误差或通用物体分割。
6. §5–6 归纳了专用技能的参数效率。缺少更多 SIMPLE 训练种子（论文没有报告主表交叉种子方差）；SONIC 类低层潜接口的坐标没有明确身体部位，论文称此处结构优势变弱；跨本体共享策略仍是未来工作。
