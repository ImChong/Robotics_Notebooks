# Valeo.ai DrivoR 官方实现

- **类型：** repo
- **官方仓库：** <https://github.com/valeoai/DrivoR>
- **版本：** [fc6e5aa144bbcb5a046e22c18f1bd5cf3af8634a](https://github.com/valeoai/DrivoR/tree/fc6e5aa144bbcb5a046e22c18f1bd5cf3af8634a)
- **论文：** <https://arxiv.org/abs/2601.05083>
- **主页：** <https://valeoai.github.io/driving-on-registers/>
- **许可：** Apache-2.0；外部DINO、NAVSIM、nuPlan、模拟数据分别核对。
- **权重：** [GitHub Releases](https://github.com/valeoai/DrivoR/releases)
- **核验日期：** 2026-12-26
- **通读：** 已完成
- **核对范围：** 完整 README、LICENSE（Apache 标识与条款文件）、核心 drivoR_model、drivoR_agent、drivoR_features 的输入及目标、dinov2_lora（含实际forward）、grid_mask、transformer_decoder、scorer、drivor_loss、compute_navsim_score、AbstractAgent、AgentInput/EgoStatus、真实 YAML 及启动说明；代码树 Git 对象读取，不安装环境或下载权重，不声明全部继承 nuPlan 源码阅读。实际仓内 Nav1，Nav2需独立评测版本。
- **知识节点：** [DrivoR](../../wiki/entities/paper-drivor.md)

## 源码核对

- [drivoR.yaml](https://github.com/valeoai/DrivoR/blob/fc6e5aa144bbcb5a046e22c18f1bd5cf3af8634a/navsim/planning/script/config/common/agent/drivoR.yaml)：时间4s、interval0.5s、8姿态、64 proposals、16 register/cam、4层双decoder、256/1024、四摄像头 frame index3，lidar空、历史状态false；默认分数权重PDMS。
- [drivor_features.py](https://github.com/valeoai/DrivoR/blob/fc6e5aa144bbcb5a046e22c18f1bd5cf3af8634a/navsim/agents/drivoR/drivor_features.py)：最新相机帧实际遍历 f0,b0,l0,l1,l2,r0,r1,r2，缺失图像跳过；默认传入4路顺序 f0,b0,l0,r0，PIL resize1148×672，ImageNet mean/std。张量 B×4×3×672×1148；另计算内参/外参但默认模型不使用。每状态拼pose3、速度2、加速度2、驾驶指令4=11维；当前pose为相对最新自车坐标（不是全局GPS）。
- [drivor_model.py](https://github.com/valeoai/DrivoR/blob/fc6e5aa144bbcb5a046e22c18f1bd5cf3af8634a/navsim/agents/drivoR/drivor_model.py)：当前ego11→256 + learned queries；ImgEncoder ViT prepend scene registers，取首16后neck投影并拼成64×256；实际保留预训练cls/reg等在编码内部，不传给默认下游；LoRA作用q/v，GridMask训练时启用。轨迹decoder输出初始与各层结果，最后proposals B×64×8×3；detach后重嵌入scorer，后加ego token，6 sigmoid score logits；log-space 合成，再 argmax 取 B×8×3，pdm_score为对数排名分数（乘法项+加权和log，省略固定归一化常数）。
- 训练 `compute_navsim_score` 对预测轨迹脱离计算图，用metric cache、非反应仿真采样40×0.1s oracle 计算真实子分并回传；内部 label 额外使用地图、历史/未来标注，和推理输入不同。loss做逐目标min相加，与论文合并min不同；默认prev_weight=0/inter_weight=0 因此仅最后一层轨迹损失。6个BCE项权重1，TTC缺标2屏蔽，NC/DDC半分0.5映射0。源码可选LiDAR/BEV头但默认关闭；不能据可选分支宣称原论文使用其监督。
- **发布：** 2个release、7个.pth/.ckpt各约305.5MB（训练checkpoint大小，不是实际推理显存），另2个无效token YAML；Scaling含Nav1+65k/+134k、Nav2+65k/+134k。README明确Nav2在官方Navsim2单独复制agent与config、重新缓存、NumPy1.26.4；本仓基于Nav1，不直接当作Nav2评测。
- 仿真实验代码及权重开放，未见真车部署接口、功能安全验证或独立真实道路试验依据。补充公式和原始数值见 [论文精读](../papers/drivor_arxiv_2601_05083.md)。

## 本地核验

固定 Git 对象中 drivoR 的19个Python文件 AST 解析通过；实际 three_to_two_classes 函数从 AST 提取，以 NumPy 合成数组验证0.5映射0且0/1/2保留；三项 YAML 尺寸、时间与摄像头配置断言通过。不是PyTorch网络推理或驾驶仿真。
