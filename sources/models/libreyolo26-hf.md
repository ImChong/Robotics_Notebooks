# LibreYOLO26 权重登记与上游许可核查

- **模型组织：** <https://huggingface.co/LibreYOLO>
- **代表权重：** [n](https://huggingface.co/LibreYOLO/LibreYOLO26n) · [m](https://huggingface.co/LibreYOLO/LibreYOLO26m) · [xl](https://huggingface.co/LibreYOLO/LibreYOLO26xl)
- **核对范围：** 2027-01-01 HF API author=LibreYOLO&search=LibreYOLO26：30个公开非 gated repo，全部含 .pt、README、LICENSE、NOTICE 与 license:apache-2.0。30个固定 SHA 的模型卡和 LICENSE 文件逐一下载核验（30份 Apache 2.0 文本 SHA-256 相同）；未下载 .pt 或运行模型。
- **通读：** 已完成

## 许可证与训练来源分层

1. 25 个成品（五任务×五大小）外加五个 obj365 检测预训练。30/30 模型卡及 LICENSE 均声明 Apache-2.0。
2. 检测、分割、姿态、定向框及 obj365 共25卡明示来自 D-FINE Objects365 checkpoint，由 PaddleClas ImageNet HGNetv2 权重衍生；先完整训练 Objects365 v2，再分别 COCO、DOTA 任务微调（n 的前层为自建）。五个分类模型由 timm/PaddleClas ImageNet HGNetv2 起始再用 ImageNet-1K微调，无 D-FINE/Objects365 路径；仍需核自身数据/权重条款。
3. [D-FINE README](https://github.com/Peterande/D-FINE) 的 License note 明确 Objects365 衍生检查点不能视为 Apache-2.0 商业许可已清；[官方仓协作者答复 #357](https://github.com/Peterande/D-FINE/issues/357) 也明示其代码及 COCO-only checkpoint 为 Apache，而 obj365/obj2coco 不保证获得商用清权，需取得相关权利人许可。
4. [Objects365 官方下载说明](https://www.objects365.org/download.html) 明示数据仅限 academic purpose；标注及网站 CC BY4.0、软件 MIT 与图像权利另列，图像版权不属该 consortium。该数据条款与 LibreYOLO26 下游许可证声明的关系需要按具体链条核对，不能仅凭最终 Apache 标签保证企业商用或再分发。此处为可追溯的技术/许可风险，不判定训练衍生权利的法律效力。
5. 主库 LibreYOLO MIT 与模型家族 Apache-2.0 区分；其他库/模型 license、NOTICE、数据及部署硬件依赖各自审核，不把同项目所有145族都称 Apache。

## 提供给复现者的边界

选择同一固定 checkpoint、同一目标样本及训练许可，保存 SHA 与 LICENSE/NOTICE；不依靠主页宣传来判断权利。官方下载文件存在与独立性能复现是两回事。
