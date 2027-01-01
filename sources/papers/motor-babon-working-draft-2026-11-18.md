# MOTOR: Musculoskeletal Optimisation Through Open Robotics Simulation

- **机构/作者：** Babon Innovations B.V., Utrecht, Netherlands；J.P. Kardolus。
- **原文：** https://github.com/Babon-Innovations-b-v/motor/blob/bb9b7a1f8389803c0aa3f511fb0c00779a3dba58/paper/motor/main.pdf
- **版本：** 2026-11-18 working draft（24 页，未确认同行评审或 arXiv 发表）。
- **代码：** https://github.com/Babon-Innovations-b-v/motor
- **核对范围：** PDF 正文 §1–4、附录 A–E、表 1–13 及图注/图表文字、参考文献目录；版本对照见 [仓库与新测量](../repos/babon-motor.md)。不声称逐篇阅读参考文献、独立运行全套仿真。
- **通读：** 已完成

原论文不是从一张静态照片直接测量肌肉力；输入为连续 SOMA 姿态、皮肤和质量/身高等，估计模型广义坐标、关节力矩、地面反力、肌肉激活及力。草稿模型是旧 416 肌肉版本，不可与后续 444 商用模型混用。

- 式 (1)–(3)：关节位姿由各骨组旋转偏差、解剖 marker 和骨顶点在皮肤外深度加权最小化，硬约束关节范围/耦合；旧模型 416 肌肉、86 bones、132 joints，102 landmarks 中 84 用于拟合，21 骨组（20 驱动 frame bone）。Level 1 在 21 synthetic SOMA 身体、7 动作片段上调通用常数（不使用实测关节角）；Level 2 抽约 30 帧拟合个体 marker/内部关节位置，范围 3 cm；Level 3 固定常数逐帧 IK，6 Hz 零相位低通后求导。
- 式 (4)：三轮 RRA 降低骨盆平衡 residual，允许段旋转总修正 ≤5°、骨盆平移 ≤2 cm、质量变化 ≤2%；地面由 MoGe-2 估计，距皮肤接触点 5 mm 内接触，已识别站脚可容许 5 cm。接触阈值在 subjects 2–5 选取，7–11 留出。
- 式 (5)–(6)：先以骨盆六个平衡方程在非负摩擦锥边系数中求 GRF，再固定接触力求 0≤激活≤1、止挡/韧带力及最小平方激活；肌肉力来自 MuJoCo 力长速度/被动力曲线和力臂，非传感实测。作者报告微小接触扰动一次性联合优化可使激活变化达 1.0，而两阶段为 ≤0.005。残余/关节 reserve 只记录不施加、不是 forward simulation。
- 旧版 716/720 个单目输入（144 trial×5 camera，9 subjects；4 失败为求解不收敛/超时）。与 OpenCap 对照按四活动等权；非 drop jump、45°相机 15 角 MAE 5.6°（OpenCap Monocular 4.8°），去各 trial 常偏置 3.1°；双脚合计竖向 GRF MAE 13.3% BW（±45° 两个相机各自单目运行；OpenCap 双目是 11.4% BW）；关节 moments 2.17% BW×height（OpenCap 1.22%）。活动/被试/角度数及原比较不同，不能宣称全面超过。
- 附录表5（159 trial、旧版）用实验室运动+测力台替换输入后，非跳落 moments MAE 降至 0.42–0.80% BW×height；表6 骨盆 residual 全部 716 trial median force 7.2% BW，远超 2% BW 目标，仅平均 20.4% frame 同时满足力和力矩阈值，无 trial 全帧达标；表7 EMG mean Pearson r=0.23、特定肌肉可负相关，不能把模型输出当实测肌力。
- 表9/10 旧版 L4 GPU median 66.214 秒/recording（715 runs，35–789 秒），仅 solver，不含视频 pose estimate；OpenCap 参照计时是既有发布结果、硬件未知，非同条件在线 benchmark。单帧静态输入无法从运动学差分恢复实际速度/加速度或未知外力。
- 正文与附录均区分作者估计、实验室基准和实际的局限；无医疗/个体肌力测量有效性保证，亦不构成人形机器人真机控制验收。

## Wiki

- [MOTOR](../../wiki/entities/paper-motor-babon.md)
