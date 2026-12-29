# OpenLAM: A Latent Action Foundation Model for World Modeling and Robot Control

- **原文：** [2026-12-28 技术报告 PDF](https://primotion-ai.github.io/OpenLAM/OpenLAM.pdf)。
- **作者：** Zuojin Tang（项目负责人）、Yunchuan Peng、Jingzhou You、Zeyu Guo、Yechi Liu、Renwen Cui 等，Xinyuan Chang、Zhiheng Ma、Gang Pan 通讯。
- **机构：** Primotion、浙江大学、西安电子科技大学、西安交通大学、中国科学院自动化研究所、深圳先进技术大学等。
- **核对范围：** 58页§1–8、参考文献、附录A–E、表1–32及图1–25图题；官方仓库、模型卡与公开文件目录。
- **通读：** 已完成

## 核读笔记

- 11数据源共21,762.75h，72M唯一帧对（多视角各计帧对、时长只计一次）；人视频61.47%、真机22.91%、仿真15.62%按帧对。固定约0.4s同视角224×224两帧，空间/因果时间注意，读取后帧7×1024连续后验槽。VAE用RGB MSE+β=.0002 KL，无动作标签；训练采样，离线标注用后验均值；48 B200、1440 pairs/update、50k步。1B/3B/7B/14B总参数含decoder；主teacher14B-50k。
- LARY 14B平均MSE .3186/Top1 66.60%，3B MSE .3131更好，7B Top1 66.66更好；四项YAM每项20次，14B 10k→50k 53.75→78.75%，1B 47.5→67.5%；离线指标不等价闭环。7×128优于1×1024；连续 vs VQ 5k同LR，10k以后LR不同。
- Wan17帧16过渡，以每4步同槽拼接，28×4096上下文替代文本；条件native命令0.2、dropout0.1，辅助运动损失λ=.05，50 Euler CFG3；16GPU/3k步，96k windows重复抽样，1.536M pairs。RT1/nuScenes各40 clip，PSNR19.40/21.00，LPIPS.232/.310较强，但SSIM .737/.589不及最优；其他文献分辨率不同。MIND重建96对不是原840，500步，同条件平移NRMSE .521→.353、imaging53.82→61.26，旋转RPE 1.580→2.205（越低越好）。源动作替换为零的视频MSE仅示条件敏感性。
- WAM每步每视角7168维，32×3=96 LA token；视频每4步9帧，视频→LA→原生action方向mask，三流独立噪声联合denoise，λ=.1，LA宽4096。π0.5无视频流，视角独立7168→2048目标投影，LA与action共享expert及flow时间，联合denoise只执行原生动作，不需teacher或未来帧。
- LIBERO 99.4%；Plus 71.0 vs OpenWAM-α69.2（89.0是Qwen-RobotManip）；Pro 189/800=23.625% vs183/800=22.875%；OOD20.5 vs15.8（26.8是π0.5，不是OpenLAM），Goal34.8→50.8%。RoboTwin Clean2Random 70.1 vs69.0；VLABench61.3 vs58.9；DexJoCo-X71.67 vs70.95（7手×6任务×20=840），三任务下降。注意首页汇总图标与正文表12/13不一致时以正文为准。
- 真机π0.5 65/120→94/120（54.2→78.3%），六项由评测后选择不下降任务，两个插入也参与超参选择；不是全部预注册任务的总体收益。OOD 27.5→52.5%按三任务等权，plug两个表面先均值；Wuji四项各20次 40→60%，同时改注意mask，不可归因仅LA。每试验1000s含重试；部分图示为遥操作。Piper与折盒LR schedule不同。
- 仿真FAAS82双手每手3位置+6D旋转+32槽，按手型耦合mask；Wuji原生80维表示58 active。推理H20输入已驻GPU、10 denoise，WAM LIBERO683.51→919.23ms，DexJoCo-X907.34→1187.08ms，π0.5 68.95→80.83ms；不含传输、预处理、动作解码和执行。非控制频率。

[知识页](../../wiki/entities/paper-openlam.md)
