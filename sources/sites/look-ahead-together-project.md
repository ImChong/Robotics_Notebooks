# Look Ahead Together 官方项目、权重及数据

- **原文：** https://look-ahead-together.github.io/
- **论文：** https://arxiv.org/abs/2612.45387
- **代码：** https://github.com/y-y-sheng/Look-Ahead-Together-Act-Locally
- **模型：** https://huggingface.co/YuYangSheng/Look-Ahead-Together-Act-Locally
- **数据：** https://huggingface.co/datasets/YuYangSheng/Look-Ahead-Together-Act-Locally
- **核对范围：** 2026-12-30项目页HTTP200，全部正文、方法、结果及替换实验；HF模型卡与API revision c98bfb0e316cbeb893e3bfd03aab5a1be396ec39；数据卡/API revision ccc7f2a24655e46f2c6f3bf8a260df7d6ca5839e，非gated且公开。未下载全部权重与大数据。
- **通读：** 已完成
- **映射：** [Look Ahead Together](../../wiki/entities/paper-look-ahead-together.md) · [论文](../papers/look-ahead-together-2612-45387.md) · [代码](../repos/look-ahead-together.md)

权重27文件合计12,448,507,378 bytes，单次训练的16个Expert和Brain、Stage A和文本缓存，非三seed全部权重；专家MIT，Brain mixed-see-card，有CC-BY-NC VGGT教师衍生许可风险。数据7文件合计4,568,211,377 bytes，PlaceFood/ThreeRobotsStackCube各150条重新采集，另四任务及三单臂预训练任务来自FACEONG/RoboFactory_Dataset。前者原训练场景初始物体位置不符，后者原相机视角重复，使用v2场景改正。示范为成功运动规划轨迹，训练seed<1000，评估3000–3099不重叠。
