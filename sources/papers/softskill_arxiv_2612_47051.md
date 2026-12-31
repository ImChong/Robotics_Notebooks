# SoftSkill — Unlocking reliable dexterous manipulation from real-world online learning through a soft hand

- **原文：** https://arxiv.org/abs/2612.47051v1
- **正文及补充材料：** https://arxiv.org/html/2612.47051v1
- **版本：** v1，2026-12-29；截至 2026-12-31 核对。
- **作者：** Longyan Wu、Jieji Ren（共同一作）、Jun Jiang、Chenghang Jiang、Xinyu Yang、Junxi Zhou、Ziye Wang、Bangjun Wang、Ran Huang、Ningbin Zhang、Zhenjie Yang、Hongyang Li、Guoying Gu（后两位通讯）。
- **机构：** 上海交通大学、上海创智学院（Shanghai Innovation Institute）、香港大学、复旦大学。
- **项目：** https://opendrivelab.com/SoftSkill （直接访问 403；官方仓库及论文可读）
- **代码：** https://github.com/OpenDriveLab/SoftSkill
- **数据：** https://huggingface.co/datasets/OpenDriveLab-org/SoftSkill_dataset
- **核对范围：** arXiv HTML 正文 Fig.1–5、Discussion、Materials and Methods（S1–S5 公式）、Supplementary Fig.S1–S2、Tables S1–S9、10 部视频及数据说明，核对配套项目 README、公开代码与数据卡；未播放全部视频、未下载完整数据或执行真机训练。
- **通读：** 已完成

## 原文要点

- 9 个气动弯曲自由度加拇指基座 2 个旋转自由度；低层固定原语将 11 个独立执行变量压为 1 个离散手势指令。PiPER 6-DoF 手臂＋两路 640×480@30fps RGB。
- SoftUMI VR 示教于 30 Hz 记录，离线 IK；π0.5 针对任务 SFT，预测 6 关节相对偏移与原语。冻结 VLA，8 层双向 Transformer 读出 2048 维 RL token，8 层重建解码器部署弃用；20% teacher-forcing token 置零。阶段预测器利用历史 token 和状态，2K+1 相位、连续预测同意并按序前进。
- 每关键阶段独立 actor、双 critic、目标网络及 replay；阶段末成功 +1，失败/其他步 0，阶段末 terminal 不跨段 bootstrap。训练并行 AdamW、1e-4、γ=.995；干预监督、参考约束与残差平滑。人工标注与重置仍需要。
- Table S4：抓取 25/30→30/30，淘洗 16/30→28/30，单页翻书 24/30→30/30；S5 六新环境各自从同一 SFT 出发适配，77/180→180/180，不是环境零样本；橙子受扰动 0/30→28/30。
- Table S8：100 示范原语 13/30、逐关节 0/30；360 示范分别26/30、13/30。因此匹配约43.3%成功率时使用 100/360=27.8% 示范；十人界面试验总时间下降77.2%、剔除准备和校准仍下降36.2%，不是训练算力节省。
- Table S6：原环境抓取100示范15.03分钟，适配23 clips（2.72分钟、1.81分钟主动键盘时间）；6新环境 15–20 clips/环境；翻书93示范+55 clips；淘洗150示范+23 clips。表 S7 训练环境15个未见物体15/15，6环境23种未见对象90/90（已适配环境），29书签29/29，4食材4/4。人机互动为 VLA 演示，不属3项定量测评。
- 300 kPa 双腔指报告9.24N，拇指4.8N，包络举起5.5kg 仅整手演示；非每指负载或碰撞安全认证。仍缺连续手内调整原语与自动 reset。

## 配套入口

- [源码核对](../repos/softskill.md)
- [项目页核查](../sites/softskill.md)
- [知识页](../../wiki/entities/paper-softskill.md)
