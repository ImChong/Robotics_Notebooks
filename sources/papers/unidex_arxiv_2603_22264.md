# UniDex: A Robot Foundation Suite for Universal Dexterous Hand Control from Egocentric Human Videos（arXiv:2603.22264）

- **标题：** UniDex: A Robot Foundation Suite for Universal Dexterous Hand Control from Egocentric Human Videos
- **作者：** Gu Zhang\*†, Qicheng Xu\*, Haozhe Zhang\*, Jianhan Ma\*, Long He\*, Yiming Bao\*, Zeyu Ping, Zhecheng Yuan, Chenhao Lu, Chengbo Yuan, Tianhai Liang, Xiaoyu Tian, Maanping Shao, Feihong Zhang, Mingyu Ding, Yang Gao, Hao Zhao, Hang Zhao, Huazhe Xu
- **机构：** 清华大学（Tsinghua University）、上海期智研究院（Shanghai Qizhi Institute）、中山大学（Sun Yat-sen University）、北卡罗来纳大学教堂山分校（UNC-Chapel Hill）
- **发表：** CVPR 2026（arXiv:2603.22264v1，提交于 2026-03-23；Accepted by CVPR 2026）
- **原始链接：**
  - arXiv 摘要：<https://arxiv.org/abs/2603.22264>
  - HTML 全文：<https://arxiv.org/html/2603.22264>
  - 项目页：<https://unidex-ai.github.io/>
  - 官方仓库：<https://github.com/unidex-ai/UniDex>
  - HF 模型与标注：<https://huggingface.co/UniDex-ai/UniDex>
- **入库日期：** 2026-12-30
- **通读：** 已完成
- **核对范围：** 通读 `https://arxiv.org/html/2603.22264` 全文（Abstract、§1–§7、Appendix A–E 含 FAAS 映射与 UniDex-Cap 标定）、项目页 `https://unidex-ai.github.io/`、GitHub `unidex-ai/UniDex` 根目录/`README.md`/`train.py`/`finetune.py`/`HandAdapter/`/`src/unidex/`/`scripts/` 与 HF `UniDex-ai/UniDex` 文件清单；未在本地 GPU 或真机复现。

## 论文核心要点（v1 原文核对）

1. **UniDex-Dataset（§3）：** 基于 H2O、HOI4D、HOT3D、TACO 四个第一视角 RGB-D 数据集，经两阶段人机协同重定向（PyBullet 多末端 IK + dummy base `T_offset` Web GUI 调整 + mimic 关节迭代修正 `q_js = k*q_jm + c`）与视觉对齐（WiLoR + SAM2 遮罩人手后嵌入机器人手点云并重投影）构建 52K 轨迹 / 9M 帧（30 fps），覆盖 **8 只灵巧手**（Inspire、Leap、Shadow、Allegro、Ability、Oymotion、Xhand、Wuji；6–24 主动 DoF）。
2. **FAAS 统一动作空间（§4.1 & Appendix C）：** 82 维向量（双腕 18 维 = 2×(6D 旋转 + 3D 平移)，双手各 32 维关节槽；每手 21 个基础共享槽按功能分配：0–4 拇指、5–9 食指、10–14 中指、15–19 无名指、20–24 小指，25–26 为 Shadow 额外腕关节，27–31 预留给新灵巧手）。
3. **UniDex-VLA（§4.2 & Appendix A）：** 沿用 π₀ 架构，将 PaliGemma 的 2D SigLIP 替换为 3D 点云编码器 Uni3D（输入单视角彩色点云 `P_t`、语言指令 `ℓ_t`、FAAS 本体状态 `q_t`），输出相对于块首帧的相对腕 pose 与 FAAS 手关节 `H`-step action chunk；采用条件流匹配目标与前向 Euler 积分（`δ=0.1`）。
4. **训练开销（Appendix A.2–A.3）：** 预训练用 8×NVIDIA H800、total BS=128、3 epochs（~30k steps，约 24 h），lr=1e-4 余弦衰减；后训练每任务用 2×H800、BS=8、50 epochs（~3k steps，约 4 h；DemoGen 增广 2 epochs ≈ 2.5 h），lr=2.5e-5。
5. **真机实验（§5）：** 7-DoF Franka + RealSense L515，5 个工具任务（Make Coffee / Sweep Objects 用 Inspire；Water Flowers / Cut Bags / Use Mouse 用 Wuji），每任务 50 条遥操示范、20 次试验：
   - 平均任务进度：DP 29.0%±19.9%、DP3 35.0%±17.1%、π₀ 38.0%±7.4%、UniDex-VLA (No Pretrain) 32.5%±18.5%、**UniDex-VLA 81.0%±12.1%**；
   - 最终成功率：DP 22.0%、DP3 30.0%、π₀ 35.0%、No Pretrain 23.0%、**UniDex-VLA 76.0%±17.8%**。
6. **跨手零样本迁移（Fig. 10）：** Make Coffee 在 Inspire 训练后零样本部署到 Wuji（40%，π₀ 0%）与 Oymotion（60%，π₀ 10%），每设置 10 次试验。
7. **UniDex-Cap 人机共训（§5.4 & Appendix D）：** Apple Vision Pro（手/头姿态）+ RealSense L515（RGB-D）3D 打印刚性支架，滑块标定外参 `T_RS^VP`；Make Coffee 上呈约 **2:1 人–机置换斜率**（2 条转换人类示范约顶替 1 条真机示范），且人类示范采集速度快约 **5.2×**，但 `r=0` 纯人类数据时成功率仍近零。
8. **局限（§6）：** 尚未利用大规模无动作标签（action-free）的第一视角视频数据；未处理力/触觉闭环。

## 对 wiki 的映射

- 主实体页：[UniDex](../../wiki/entities/paper-unidex.md)
- 官方项目页归档：[unidex.md](../sites/unidex.md)
- 官方仓库归档：[unidex.md](../repos/unidex.md)
- 线索来源：[wechat_shenlan_dexterous_hand_2026_review_2027_outlook_2026-12-30.md](../blogs/wechat_shenlan_dexterous_hand_2026_review_2027_outlook_2026-12-30.md)
