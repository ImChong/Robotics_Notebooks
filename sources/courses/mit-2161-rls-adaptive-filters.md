# MIT 2.161 · Introduction to Recursive-Least-Squares (RLS) Adaptive Filters

- **作者与发布方：** Derek Rowell，MIT OpenCourseWare，《Signal Processing: Continuous and Discrete》，2008 年秋季。
- **原文：** [官方讲义入口](https://ocw.mit.edu/courses/2-161-signal-processing-continuous-and-discrete-fall-2008/resources/rls/)；[完整 PDF](https://ocw.mit.edu/courses/2-161-signal-processing-continuous-and-discrete-fall-2008/0908e93cb4f31eac9150b14c1ffdf328_rls.pdf)。
- **核对范围：** 2026-12-12 通读 PDF 13 页（含封面），含 §§1–4、式 12–17、MATLAB 示范、三组信号例程及矩阵逆引理；未运行例程。
- **通读：** 已完成

## 原文要点

- §2 从指数加权最小二乘出发，用矩阵逆引理做秩一更新；无需每个采样周期对相关矩阵重新求逆。遗忘因子改变新旧观测权重，不是参数可信度评分。
- §2.4 和例 1 展示单一正弦可由两阶预测器表示，但三阶系数不唯一。输出可预测，并不等于参数确定；缺乏激励时不能仅凭低残差接受参数。
- §3 的教学函数先初始化，再在每个样本更新延迟输入、误差、增益、逆相关矩阵与系数。§4 的抑制示例是数字滤波，不是机械臂闭环控制验证。

## Wiki 映射

- [递归最小二乘辨识](../../wiki/methods/recursive-least-squares-control.md)
