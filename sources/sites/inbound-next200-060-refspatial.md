# RefSpatial-Bench｜固定一手资料核对

- **类型：** sites
- **一手原文：** <https://huggingface.co/datasets/BAAI/RefSpatial-Bench/raw/main/README.md>
- **核对范围：** 作者数据卡、字段、三种切分、科研归属和评测定义。
- **核对日期：** 2026-12-12
- **通读：** 已完成

## 核对要点

数据卡列 location 100、placement 100、unseen 77，单条有 image、mask、object、prompt、suffix、step 等字段；扩展的 RefSpatial-Expand 是另一数据卡。

## 工程应用与适用边界

评测固定同一数据卡版本和分割，报告不同指令类型的识别，避免将训练包和基准 split 混用。

图像掩码标注衡量指代选择，不提供机器人控制轨迹、抓取动作或物理任务执行率。
