# GPT-6 Astra Visuo-Tactile Policy（arXiv:2610.26846）

> 来源归档（paper）

- **标题：** GPT-6 Astra Is a Native Visuo-Tactile Policy for Contact-Rich Manipulation
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2610.26846>
- **PDF：** <https://arxiv.org/pdf/2610.26846>
- **项目页：** <https://tactalent.github.io/>
- **代码：** <https://github.com/ccyydd/TacTalent>
- **入库日期：** 2026-10-31
- **线索来源：** [一张照片变成仿真场景，机器人真能用吗？｜附代码与项目入口](../blogs/wechat_embodied_station_50_papers_scenerig_photo_to_sim_2026-10-31.md)（具身智能小站，2026-10-31）
- **一句话说明：** TacTalent以视觉接口输入触觉RGB图像，用少量示范驱动闭环操作；两套仿真基准显示接触信息价值，采样规模、推理成本与真机验证需一起看。

## 开源状态

- **已开源**（步骤 2.5 核查，2026-10-31）：仓库可达（git ls-remote）。项目页 HTTP 200。

## 历史摘录（二手线索；原文核对见下）

- 把触觉图像直接交给通用模型。
- TacTalent以视觉接口输入触觉RGB图像，用少量示范驱动闭环操作；两套仿真基准显示接触信息价值，采样规模、推理成本与真机验证需一起看。
- 指标：公众号未给具体数字，本页不引用。

## 对 wiki 的映射

- [paper-tactalent-gpt-6-astra-visuo-tactile](../../wiki/entities/paper-tactalent-gpt-6-astra-visuo-tactile.md)
- [单图重建仿真、VLA 适配评测与跨形态世界模型：具身智能小站 10-31 期 50 篇阅读坐标](../../wiki/overview/embodied-station-2026-10-31-50-papers-technology-map.md)

## 作者全文核对

- **固定全文：** <https://arxiv.org/pdf/2610.26846v1>
- **核对范围：** 22 页作者全文；方法、实验协议、结果与适用边界，表格或补充细节见下。
- **通读：** 已完成

表 4 完整 API 响应中位数为视觉 15.4 s 与视觉加触觉 14.0 s（P90 46.3 s 与 44.0 s）。只含去重且正输出 token 的有效响应，排除模拟执行，每次响应可发多个动作。

不同输入阶段的请求构成与服务条件不同，观察到的中位差不证明触觉会降低推理时延；也不是硬件实时伺服的证据。

静态源码复核：[`75441c18`](https://github.com/ccyydd/TacTalent/tree/75441c18c3054b6032c4923f4047b9deaef26694)。核对 README、`scripts/evaluate.sh` 与 CLI 分发（评估仓库，不含本地模型权重），不等同于运行或验证论文结果。
