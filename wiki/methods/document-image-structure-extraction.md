---
type: method
tags: [document-ai, ocr, structure-recognition, data-quality]
topic: [perception]
status: complete
updated: 2027-01-01
related:
  - ../entities/paper-ocrbench-v2.md
  - ./yolo26-ocr-document-parsing.md
  - ../comparisons/pdf-engineering-drawing-pmi-ocr-vlm.md
  - ../concepts/perception-coordinate-postprocessing.md
original:
  - ../../sources/blogs/darkchem.md
  - ../../sources/sites/sjtu-yang-lab-ocsr.md
sources:
  - ../../sources/blogs/darkchem.md
  - ../../sources/sites/sjtu-yang-lab-ocsr.md
summary: "以 DarkChem 与 Yang Lab OCSR 为跨领域案例，分解文献中的图像结构识别、跨区域记录组装、来源追溯和分层质量评测。"
---

# 文献图像结构化提取与分层评测

## 一句话定义

文献图像结构化提取将图纸、图表和手绘内容转成可校验的对象、关系和记录，并保留每项结果指回原文的证据。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| OCR | Optical Character Recognition | 识别文字、数字与标点 |
| OCSR | Optical Chemical Structure Recognition | 从化学结构图推断分子图 |
| SI | Supporting Information | 论文支持信息，常含正文省略的表格和对照 |
| SMILES | Simplified Molecular Input Line Entry System | 以字符串表示分子结构 |
| CSV | Comma-Separated Values | 按行列导出的文本表格 |

## 为什么重要

字符能读对，连接关系、标签归属或记录边界仍可能错。DarkChem 的公开示例跨结构图、表格与手写页，展示了取证位置和记录结构的重要性。对机器人数据工程也有相似问题，例如机械图纸上的公差值即使读对，挂到另一个孔或基准上也会生成错误的检验项。

## 核心原理

### 主要技术路线

先定义提取对象，再选择识别与验收粒度。对单幅结构图，目标是对象和连接关系。对整份文献，还要把图、表、正文和支持信息中的字段关联为一行可复核记录。下面按两项公开服务说明绘制输入和输出，框内文字表示服务宣称的功能。

```mermaid
flowchart LR
  IMG["单张分子结构图"] --> REC["结构识别"]
  REC --> STRUCT["可编辑 CDXML、SMILES/CXSMILES、备注"]
  PDF["正文 PDF 和可选的支持信息 PDF"] --> EXT["文献记录提取及结构核验"]
  EXT --> RECORDS["交互结果、离线网页 ZIP、反应 CSV"]
```

两个入口的输出粒度不同。网页任务导出说明为 41 列 CSV，DarkChem 博客报告的是 159 字段的研究数据结构。两者之间的字段映射和后端版本关系在公开资料中尚未披露。

## 工程实践

| 验收层 | 适合分别统计的指标 | 机器人文档处理示例 |
|---|---|---|
| 版面定位 | 按来源及版式分组，统计关键区块召回率 | 找齐图纸的视图、标注与附表 |
| 对象和关系 | 统计字段严格匹配、连接关系匹配及整图精确匹配 | 检查尺寸、引线与目标要素的对应关系 |
| 文档记录 | 统计跨区域组装的精确率、召回率和复核修订率 | 确认检验项绑定正确图号、版次、视图和基准 |

保存文档标识、版本、页码和图表区域，保留原始读数、规范化值及人工修订状态。评测按原始版面和标注版本分别报告，保留难例与空缺。把未提取、未报告和明确记录的零值分开编码。DarkChem 作者发现，在其催化文献切片中，支持信息中的优化和对照表保留的低结果占比显著高于正文底物表。机器人实验报告也可按正文、附表和日志分层检查缺失情况。

## 局限与风险

- **评测口径。** DarkChem 博客报告，人工校准与马库什结构集为 1,850 张、100.00% 精确匹配。其表中原始插图 SMILES 为 298 张、90.94%，原始插图完整分子图为 1,061 张、66.35%。评测集、输出粒度及标签状态都不同，不能把数值差当成同批图像上单一因素造成的性能变化。
- **发布范围。** DarkChem 是作者团队的研究项目，博客直接引导读者使用上海交通大学 Yang Lab 的服务。网页公开示例可以检查，任务需要邀请码。2026-12-23 核查时识别引擎离线。研究系统和线上服务的对应版本、后端源码、模型权重及完整语料均未在核查的入口公开列出。
- **复现范围。** 源码运行时序图不适用，公开界面说明只支持核对功能边界。服务未实跑，博客报告的分数也未经独立复现。迁移到机械图纸时需使用该领域的标注和验收指标。

## 关联页面

- [YOLO26 + PP-OCRv6 文档 OCR](./yolo26-ocr-document-parsing.md) 说明怎么定位并识别文字，以及如何保留图像坐标。
- [PDF 工程图纸 PMI 提取](../comparisons/pdf-engineering-drawing-pmi-ocr-vlm.md) 说明如何将识别结果变成可追溯的机械检验项。
- [感知后处理与坐标变换](../concepts/perception-coordinate-postprocessing.md) 解释缩放、裁切后如何将区域映射回原图像素坐标。

## 参考来源

- [DarkChem 作者团队博客归档](../../sources/blogs/darkchem.md)
- [Yang Lab OCSR 与文献反应提取服务归档](../../sources/sites/sjtu-yang-lab-ocsr.md)

## 推荐继续阅读

- [OCRBench v2.2](../entities/paper-ocrbench-v2.md)：双语困难 OCR 与视觉定位 benchmark，公开/私有加权分别核对；不能代替现场图纸字段级验收。

- [DarkChem 中文项目页与交互图表](https://comdec.github.io/darkchem/zh/)
