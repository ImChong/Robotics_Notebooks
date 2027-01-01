# PanoExchange: Consistent Multi-Agent World Modeling with a Shared Panoramic State
- **类型：** paper
- **原文：** https://arxiv.org/abs/2612.47118v1 · https://arxiv.org/html/2612.47118v1
- **项目：** https://haowensun-me.github.io/panoexchange
- **代码：** https://github.com/sunboy0617/PanoExchange
- **数据：** https://huggingface.co/datasets/Sunboy0617/PanoXAgent
- **作者：** Haowen Sun、Yiwei Zhang、Ruian Zeng、Yanran Zhang、Wenzhao Zheng、Jie Zhou、Yap-Peng Tan、Jiwen Lu
- **机构：** 清华大学、加州大学伯克利分校、VinUniversity
- **日期：** 2026-12-29
- **核对范围：** 文本正文§1–6、公式1–5、图注、实验表、39参考文献及补充A–D（表A–D、数据、模型、失败案例），官方项目页/推理代码入口；未逐帧核对视频或重跑生成。
- **通读：** 已完成

初始视图DA3估计深度（已标定相机，过滤sky、低置信5%），投影至平均位姿ERP并补空洞，FLUX.1 Fill/Gimbal360 LoRA16、6000步、8 H20、960×1920。Stage2共享POV Wan2.2 Fun camera control 5B、独立pano TI2V-5B，共用VAE，77帧15fps→20 latent时步；视角480×832、全景480×960，14处层间交换（30块中索引1,3..27之后）。用初始视图+全景六透视crop估深构建初始网格，射线中心及4偏置最多2表面交点，投影可见筛选，3×3双线性邻域、ERP seam wrap，全景与透视双向残差注意力。无有效对应时保留特征。Stage2 GT初始全景训练，推理完成全景；rank64 LoRA和交换模块8H20，lambda pano=0.25。提供相机轨迹及描述条件，不生成机器人动作。真实时变场景表面变化可破坏初始几何近似。

PanoXAgent CARLA+SimWorld，21,690训练、533双智能体测试（3类相机运动），50三、50四智能体测试，77帧同步。GPT6规划/渲染，Qwen3.8 Flash验证0.5门槛、caption，动作从相机轨迹导出。L3 PSNR18.20 vs Gamma16.87、LPIPS0.3056 vs0.4398；双智能体重叠PSNR16.94 vs Solaris15.54、重投影MAE0.104 vs0.118（GT深度与姿态掩码，仅评价）。3/4智能体仅两智能体训练；50×2测试比Gamma基线提升（FVD150.03/100.87 vs467.04/429.14）。200个消融 No exchange PSNR16.56、Global17.09、局部18.32；作者报告。定性图部分使用GT初始全景展示联合生成，不能当完全预测初始场景。蓝车形状变形、位置漂移仍出现；合成视频一致性不是机器人控制成功。
