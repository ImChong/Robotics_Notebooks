# MIT 16.30/31 Topic 11: Full-state Feedback Control（全状态反馈与极点配置）

> 来源归档（course）

- **来源：** MIT OpenCourseWare，Jonathan How，Feedback Control Systems，Fall 2010。
- **原文：** [课程第 11 讲 PDF](https://ocw.mit.edu/courses/16-30-feedback-control-systems-fall-2010/c553561f63feaa6173e31994f45f0c60_MIT16_30F10_lec11.pdf)
- **核对范围：** 通读 Topic 11 全章：11–1 至 11–19 的完整讲义、算例和末页版权说明；包括 SISO 系数比较、不可控模态反例、Ackermann 公式与可控标准形、参考前馈及 MATLAB 算例。
- **通读：** 已完成
- **入库日期：** 2026-12-12

## 方法与代码对照

- $u=r-Kx$ 把线性模型的状态矩阵改为 $A-BK$；若某模态不可控，状态反馈不能移动其极点。对可控单输入系统，可按可控标准形比较目标特征多项式与实际系数；Ackermann 公式给出同一增益。
- 11–2 至 11–10 的单输入算例选取闭环极点 $-5,-6$，得到 $K=[14,57]$。未经补偿的参考通道直流增益并不是 1；加倍或调整参考前馈并不会改变 $A-BK$ 的极点。
- 11–11 的 `step1.m` 使用已求出的增益，建立前馈校正前后两个状态空间模型，调用 `step` 对照输出。11–16 至 11–19 的 `step3.m` 增加 `tf2ss`、`place`、`freqresp`，展示多个线性系统；它们是教材内 MATLAB 仿真示例，不是机器人部署软件。本次静态核对，未执行脚本。

## 沉淀到 wiki

- [极点配置方法页](../../wiki/methods/pole-placement-control.md)
