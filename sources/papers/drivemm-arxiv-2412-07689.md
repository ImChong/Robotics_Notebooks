# DriveMM: All-in-One Large Multimodal Model for Autonomous Driving

- **原文：** <https://arxiv.org/pdf/2412.07689v1>（2024-12-10）
- **作者：** Zhijian Huang、Chengjian Feng、Feng Yan、Baihui Xiao、Zequn Jie、Yujie Zhong、Xiaodan Liang、Lin Ma。
- **机构：** 中山大学深圳校区、美团。
- **项目页：** <https://zhijian11.github.io/RoboTron-Drive/>
- **代码：** <https://github.com/zhijian11/RoboTron-Drive>
- **权重：** <https://huggingface.co/DriveMM/DriveMM>
- **通读：** 已完成
- **核对范围：** arXiv v1 完整23页、10,640,774字节，正文 §§1–5、图1–3、表1–6、公式及参考文献、补充 A–C、表S1、图S1–S16 的问答和图注；未逐条打开所引用论文；没有独立道路闭环或 GPU 实验。
- **入库日期：** 2026-12-30

## 方法和训练

单/多视角图像或视频，LiDAR先投为BEV/range图。SigLIP WebLI 384×384、2层 MLP、Llama-3.1 8B、128K vocabulary、训练8192 tokens。输入编号及文本写明视角和模态；视频特征做2×2空间池化。Stage1 LCS558K 单训 projector，batch512/1epoch/1e-3；Stage2 3M单图与143K语言样本，全参batch256/1epoch/LR视觉2e-6、其余1e-5；Stage3 1.5M单图/760K多图/501K单视角视频/145K多视角视频（多视角5帧），全参1epoch、同Stage2；Stage4 六驾驶数据共约1.5M，同batch和LR。GPT-4o-mini改写问答、部分开放题转选择题，坐标归一0–100与相机命名标准化。

## 数据口径

| 数据集 | 增强后训练样本（论文§4.1.1） | 测试 |
|---|---:|---:|
| CODA-LM | 184,480 | 2,123 |
| MAPLM | 94,970 | 6,642 |
| DriveLM | 376,181 | 15,480 |
| LingoQA | 413,829 | 500 |
| OmniDrive | 374,329 | 72,184 |
| NuInstruct | 71,842 | 16,147 |

训练六项合计1,515,631，三项由nuScenes派生，不能看作独立物理场景数。NuInstruct 当前公开测试JSON 16,129，与文章口径差18；不得假设同版本。

## 评测

表3 六数据整体 DriveMM64.18/76.67/61.30/69.20/50.25/46.30，专用模型63.62/71.76/60.02/60.80/46.40/20.13，Drive-OV63.32/74.94/59.84/70.10/49.22/41.75；整体6/6优于专用但5/6优于Drive-OV。单项有落后，不能将摘要'SOTA all tasks'当每项都领先。NuInstruct composite max((64.71+39.04+83.00−1.56)/4,0)=46.2975；与不同任务的成功率不同。BDD-X 698视频用GPT-4o给分，43.10 vs 最佳单专家39.67。表5 NuInstruct perspective/augmentation/standardization/multi-capacity 增量33.71→34.51→34.77→42.44→46.30；DriveLM QA改写47.41→59.67。表6混合数据优于分别训练模型6/6，样本数/算力是否匹配未独立证实。附录S1–S16以公开数据的问答实例展示，不是道路试验，无实车安全或闭环控制结论。

- [NuInstruct 原文](nuinstruct-arxiv-2401-00988.md)
- [官方代码核查](../repos/drivemm.md)
