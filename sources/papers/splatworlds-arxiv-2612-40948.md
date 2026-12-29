# SplatWorlds: Scaling Visual Environment Diversity with 3D Gaussian Splatting World Model for Generalizable Robot Manipulation

- **论文：** [arXiv:2612.40948v1](https://arxiv.org/abs/2612.40948v1) · [PDF](https://arxiv.org/pdf/2612.40948v1)，2026-12-24，arXiv 表注 AAAI 2027。
- **作者：** Wenzhi He、Yang Li。
- **机构：** 华东师范大学。
- **核对范围：** v1 16页，正文 §1–5、补充 A–C、图1–11、表1–18、参考文献；项目 HTML 代码和数据集按钮 disabled，未确认公开实现/下载。
- **通读：** 已完成
- **项目：** https://vpx-ecnu.github.io/SplatWorlds-web/

## 核读要点

- LLM Qwen3-VL-8B-Instruct 将100房间/100桌面/200表面布局/20光照形成 prompt；Qwen-Image-2512 (1280×720,50步)、HY-World2.0 panorama1952×960 40步→3DGS。Utonia20类、桌点组件、RANSAC平面/桌边，Qwen3-VL 四维分数0.4/0.2/0.2/0.2，has_tabletop且S>4.5，每场景最多4workspace/桌最多2边；500场景→1116环境（场景-工作区对）。
- Isaac Sim4.2 60Hz 物理，20Hz动作和观测（decimation=3）；头+两腕 RGB 640×480、14维关节本体、关节位置动作；cuRobo规划在简化桌面碰撞平面执行，前景机器人连杆与物体 Gaussians 同状态更新；每成功 seed 保存状态、动作、指令、前景、soft alpha和相机。离线按工作区刚体对齐、新背景渲染+alpha 合成，状态动作不改；可选 Difix RGB修复。背景不是完整物理碰撞场景。
- 3任务每500真仿真成功种子扩至1000，每任务固定1000轨迹只改变环境数1/10/100/500/1000。ACT不含指令、1k epochs、种子0；π0.5指令、40k steps、种子42；batch16 chunk50，π0.5 2×H20 FSDP。
- 表1 H20 8进程3.2s离线边际/样本 versus Cosmos6645.6s→2076.8×；Difix204.6s→32.5×；在线3090三进程44.8s/样本，HY-World H20 6175.2s/场景。500场景、1500在线seed、3000最终轨迹摊销1054.8s/样本 vs Cosmos6690.4s，6.3×端到端，不是2076×。
- 表2/3 ACT在未见同源0.7→69.3%（100环境）→56.3%（1000），π0.5 38.3→82.7%，规模收益依模型。表4 四来源3任务每来源每任务100回合、每配置1200，π0.5 SW1000 82.7% vs RoboSplat最佳500 72.4%，同1000对照72.0%；3 seeds 82.5±1.6 vs67.4±4.4，场景 bootstrap CI不包括训练方差。全3DGS vs 同内容平面82.7 vs70.9%。
- 表5 50轨迹/任务 SW+Difix55.8 vs Cosmos49.1%；表13 stacking Difix55.3→59.3%；未见水果54.7 vs18.8%（80次/果），独立 ray-tracing77.7 vs70.0%。
- 真机 AgileX Cobot Magic，3环境×3任务×10 rollouts，成功含重试（score≥2），各配置90次。Real 50/task 72.2%，50真+900合成1:9采样91.1%；纯合成1000/task18.9%，RoboSplat12.2%，两者交接瓶/叠块0%，物理 gap仍在。

[独立知识页](../../wiki/entities/paper-splatworlds.md)
