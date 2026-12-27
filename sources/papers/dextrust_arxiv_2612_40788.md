# DexTrust: Learning Dexterous Manipulation from Noisy Hand-Object Estimates in Monocular Videos

> 来源归档（paper）

- **标题：** DexTrust: Learning Dexterous Manipulation from Noisy Hand-Object Estimates in Monocular Videos
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2612.40788v1>
- **PDF：** <https://arxiv.org/pdf/2612.40788v1>
- **HTML：** <https://arxiv.org/html/2612.40788v1>
- **项目主页：** <https://haoxuanxu1024.github.io/DexTrust/>
- **作者：** Haoxuan Xu, Yinghao Liu, Chengfeng Zhao, Haoran Xu, Yao Sun, Liang Pan, Yuan Liu
- **机构：** 香港科技大学（HKUST）、哈尔滨工业大学深圳（HITSZ）、大晓机器人（ACE Robotics）
- **来源日期：** 2026-12-24，v1
- **入库日期：** 2026-12-27
- **核对范围：** PDF v1 共 19 页；正文 §1–5、Fig.1–6、Table 1–4、附录 A–G（Fig.7–12、Table 5–10、公式、训练配置、硬件与成功标准）与官方项目页全文、站点仓库文件列表/README。曾尝试公开模型搜索未见条目；未逐帧审阅视频也未独立跑训练。
- **通读：** 已完成

## 核心摘录

- §3.1：一段单目 RGB 视频，HaMeR 手部估计、MegaPose 物体位姿、假设已知物体 CAD 模型，重定向后得到腕位姿与指关节参考；PPO 每视频单独训练一份残差策略。公共模态误差（整手刚体位置/旋转）可由腕部修正；差分模态误差（手指局部误差及物体误差）须靠接触和运动趋势。用真值分解误差仅做离线分析，不是学习时输入。
- §3.2–3.4 / Appendix A：仿真指尖距物体表面 3.5 cm 内，拇指和其余至少两指的接触力达到 0.5 N 后 gate 锁存为 1；前阶段微弱腕跟踪、主奖励靠近物体；后阶段强调经过中心时间窗平滑的参考物体线速度/角速度（信任 1/0.8）、腕与物体位置权重降低至 0.1。腕平移残差沿视线/垂直视线范围比 6:1；慢偏差用逐维 Kalman 滤波（接触前壳体几何创新、接触后 wrist offset），旋转用 SO(3) 组合。每环境缓存自身实际到达的近物体、未接触、物体静止状态及偏差，初始 replay 概率 0.5，在第 100–240 迭代下降至 0，评估从首帧开始。
- §4.1 / Appendix A.1–A.5：Isaac Lab 2.3 / Isaac Sim 5.1，PPO 6,144 并行环境×300 iterations×24 步 = 44,236,800 control samples/策略（名义交互量）；策略 30 Hz，Wuji 120 Hz 物理，XHand / Inspire 480 Hz 物理；actor/critic MLP [1024,512,256,128] ELU，仿真物体位姿只提供给 critic（actor 读 proprio、参考和指尖接触力）；lr 5e−5，gamma 0.998，GAE 0.95。每任务平均 31.5 min（RTX 4090）是仿真策略训练时间，不包括完整视频估计、建模与部署流程。
- Table 1：单视图估计轨迹条件，45 DexYCB/30 TACO 序列，Inspire 37/45、15/30；Wuji 37/45、14/30；XHand 36/45、13/30。成功标准物体位置轨迹误差 ≤0.10 m、姿态 ≤1 rad；不完整失败，每策略从首帧评一次；不同手与不同输入分组不能当作同条件独立消融。
- Table 2 / Appendix B.2, D：ACE-Data-0 相同 OptiTrack 物体参考，改变手参考输入视角数量 K；3 个主表任务 Wuji K1 80.5%、K8 99.7%（对比 REGRIND 0%、99.0%），每条件 128 仿真 replica，误差门限 10 mm / 1 rad。额外四任务见 Table 8，部分任务效果随视角数非单调；K8 手姿态只是参考代理，不是独立真值。
- Table 3 / Appendix E.2：45 个 Wuji DexYCB 任务完整法 82.2%，去 gate 62.2%，去视线扩展或偏差各 64.4%，去 replay 77.8%；42 共同任务 lift acquisition（连续三帧高于初始物体高度 5cm）到 2.20 s 为 34/42 vs 27、28、27、33/42，不是训练收敛或抓取保持曲线。
- §4.3 / Appendix E.1：42 有接触真值的 DexYCB 序列视线偏差接触前 3.7 cm / 后 4.0 cm，横向 0.6 / 0.3 cm。接触后未平滑物体角速度误差 0.93 rad/s，高于实际速度 0.77 rad/s；对估计值和真值趋势都平滑得到的误差并不等于实时无延迟感知。接触前后观察性统计不是控制变量噪声实验。
- Table 4 / Appendix F：第一代 Wuji Hand + Tianji 机械臂，GoPro 30 fps 单视频/任务，仿真训练策略迁移真机。十任务各十次，共 76/100；清鞋、装水果、球入篮、放碗 9/10，浇水、熨烫 8/10，倒水、饮水机接杯 7/10，叠方块、切豆腐 5/10。全部指定动作完成才通过；真机策略输入 proprio、reference、fingertip forces，输出残差动作由控制器执行；未给出完整真机低层频率、传感接口及延迟。
- 开放性：2026-12-27 项目页上的 Code 指向 [DexTrust GitHub](https://github.com/HaoxuanXU1024/DexTrust)，实际公开 gh-pages 分支主要是网站、渲染示例和视频，未见训练/推理部署实现或 checkpoint。不能依据网页可交互图宣称策略可复现。

## 对 wiki 的映射

- [DexTrust](../../wiki/entities/paper-dextrust.md)
