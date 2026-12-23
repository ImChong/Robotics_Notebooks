# LAFAN1 的 Unitree G1 重定向数据

- **原始动作：** [Ubisoft La Forge Animation Dataset](https://github.com/ubisoft/ubisoft-laforge-animation-dataset)
- **训练输入：** [Hugging Face 固定修订 07ff884](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset/tree/07ff8845a94d59d4195a8ac04fe918d4e6338239/g1)
- **使用实例：** [NablaPO v1](../papers/nablapo-2611-39503.md) · [下载脚本与配置归档](../repos/nablapo.md)
- **核查日期：** 2026-12-23

Ubisoft 原始 LAFAN1 有 5 位表演者、77 段 30 FPS 序列和 496,672 帧（约 4.6 小时）。NablaPO 脚本只取上面固定修订的 `g1/*.csv`，校验 40 个文件和逐文件 SHA-256；训练从 30 FPS 重定向数据构建 50 Hz 参考缓存。论文使用 40 段、共 2.45 小时，跟踪评测覆盖相同动作库。

[Ubisoft 的原始说明](https://github.com/ubisoft/ubisoft-laforge-animation-dataset)和[重定向数据卡](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset/blob/07ff8845a94d59d4195a8ac04fe918d4e6338239/README.md)均标明 LAFAN1 为 [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/)。该许可要求署名，限制商业用途与修改材料的公开分发。同一 HF 修订的 [LICENSE](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset/blob/07ff8845a94d59d4195a8ac04fe918d4e6338239/LICENSE) 列出 Unitree 的 BSD 3-Clause，数据卡另称代码为 MIT。文件级许可标注存在差异，不能据此认定原动作或重定向 CSV 可按 BSD/MIT 商用、再分发。NablaPO 只发布下载脚本与校验值，按受限数据处理。
