# Gamma-Zero 官方项目

- **原文：** https://gamma0-robotics.github.io/
- **论文：** https://arxiv.org/abs/2612.44265
- **代码：** https://github.com/Gamma-Robot/Gamma-Zero
- **模型：** https://huggingface.co/GammaRobotics/Gamma-Zero
- **核对范围：** 2026-12-30 官方项目 HTTP200，正文、方法、结果、16项实机任务视频入口与2项扰动入口；Hugging Face 模型卡及 API 固定 revision 7ab351e267cd6ac5b8020b2c37bb0917339d0ef2，非 gated、55文件合计139,663,697,042 bytes。没有下载权重或观看所有视频。
- **通读：** 已完成
- **映射：** [Gamma-Zero](../../wiki/entities/paper-gamma-zero.md) · [论文](../papers/gamma-zero-2612-44265.md) · [代码](../repos/gamma-zero.md)

十个仿真策略、共享 VAE 与三套 prompt 表；仅权重约124.79GiB，单 checkpoint 12.17GiB + VAE 2.63GiB（不含 GPU 激活等）。模型卡说明公开评测归档是仿真，而论文 §4.3 有真实机器人试验；两者不能混为公开可运行的真机部署。

## 2026-12-31 官方榜单核验

- [HumanoidArena](https://humanoidarena.github.io/) 的 [官方表数据固定提交 49715f538dcace436188f663bc09d53105ee6106](https://github.com/HumanoidArena/humanoidarena.github.io/blob/49715f538dcace436188f663bc09d53105ee6106/js/leaderboard/data.js)，LB_UPDATED=2026-12-29。按七个任务等权重算，Gamma-Zero 单任务85.00%，多任务74.76%；RAX agent89.76%，HOI单/agent81.67/79.43%，HSI87.5/97.5%。各学习模型分别训练或共享七任务策略 vs agent 在每任务最大探索预算编译程序，不能混说总体第一。
- [LocoManiLab 官方榜](https://locomanilab.github.io/leaderboard.html)，2026-12-28 上新 DM1-Flash。直接下载 [15项 policy generalization CSV](https://locomanilab.github.io/media/results/paper-20261017/table2_main_results/summary.csv)，SHA256 `60c3b88e24eda0668f31118e4b57b547b9890955f57a990e13e5f14e71e444f0`，按 overall_avg 排序前3: DM1-Flash50.3、γ0 49.3、XR-1 47.9；独立的域随机化指标官网公告分别80.6/71.5%。这不是实机成功率。
