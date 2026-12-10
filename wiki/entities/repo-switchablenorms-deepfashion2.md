---
type: entity
status: complete
project_id: repo-switchablenorms-deepfashion2
updated: '2026-12-10'
tags:
- repo
- github
summary: switchablenorms/DeepFashion2 的仓库级技术档案；DeepFashion2 服饰检测、294 关键点姿态估计、实例分割与跨域检索基准数据集及 COCO 风格评测 API。
code: https://github.com/switchablenorms/DeepFashion2
repository_owner: switchablenorms
original:
- ../../sources/repos/repo-switchablenorms-deepfashion2.md
sources:
- ../../sources/repos/repo-switchablenorms-deepfashion2.md
related:
- ../methods/robot-visual-perception.md
- ../methods/visual-representation-learning.md
---

# DeepFashion2 仓库详情 | switchablenorms/DeepFashion2

## 一句话定义

`switchablenorms/DeepFashion2` 是大规模多任务服饰理解基准 DeepFashion2（arXiv:1901.07973）的官方资源仓库，提供数据集标注规范、COCO 格式转换脚本及四项视觉任务的本地评测 API。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| COCO | Common Objects in Context | 通用目标检测与关键点标注/评测格式，仓库通过 `deepfashion2_to_coco.py` 与 `pycocotools` 对接 |
| IoU | Intersection over Union | 交并比，用于检测/分割评测及检索任务中 `thresh=0.5` 的查询-图库匹配判定 |
| API | Application Programming Interface | 仓内 `deepfashion2_api/PythonAPI` 提供的基于 Cython `_mask` 的评测接口 |

## 为什么重要

在柔性物体与衣物感知（例如机器人叠衣、穿衣辅助与细粒度视觉检索）研究中，精细关键点（衣领、袖口、下摆等 294 个类别特定关键点）和遮挡/尺度/视角标注是重要基线资源。`DeepFashion2` 同时覆盖 13 类服饰的检测、分割、关键点估计与真实场景“消费者拍图→商店图库”跨域检索任务，提供了统一标注格式与离线评测标准脚本。

## 核心机制与资料入口

根据 `README.md`、`evaluation/evaluation.md` 与 `deepfashion2_api/` 源码，仓库核心内容如下：
1. **数据集结构与规模**：包含 491K 张图像（训练 391K、验证 34K、测试 67K）、801K 服饰实例和 873K 商店-消费者配对样本。每张图像对应同名 `.json` 标注，记录 `source`（`shop`/`user`）、`pair_id`、`category_id`（1–13）、`style`、`bounding_box`、294 维稀疏 `landmarks`（含可见性标记 `v=0/1/2`）、多边形 `segmentation` 以及尺度/遮挡/放大/视角元属性。
2. **格式转换与评测 API**：
   - `evaluation/deepfashion2_to_coco.py` 将原生 DeepFashion2 JSON 映射为包含 13 个服饰类别与 294 个关键点槽位的 COCO JSON 文件；
   - `deepfashion2_api/PythonAPI/` 基于 `cocoapi` 修改并封装 Cython 掩码模块（`setup.py` 编译 `pycocotools._mask`）：`deepfashion2_test.py` 依次对 `bbox`、`keypoints`（按预测类别切片评估对应区间的关键点）和 `segm` 调用 `COCOeval`；`deepfashion2_retrieval_test.py` 在先检测后检索设置下按 IoU >= `0.5` 计算 Top-K 召回率。

### 项目流程

```mermaid
flowchart LR
    Form["填表申请并从 Google Drive 下载数据集"] --> JSON["原生 DeepFashion2 图像与每图 JSON 标注"]
    JSON --> Convert["evaluation/deepfashion2_to_coco.py 转为 COCO 格式"]
    Build["PythonAPI/setup.py 编译 pycocotools._mask"] --> EvalDet["deepfashion2_test.py (bbox / keypoints / segm)"]
    Convert --> EvalDet
    JSON --> EvalRet["deepfashion2_retrieval_test.py (跨域 Top-20 检索)"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant User as "研究人员 / 评测脚本"
    participant Conv as "格式转换 (deepfashion2_to_coco.py)"
    participant DetEval as "检测/姿态/分割评测 (deepfashion2_test.py)"
    participant RetEval as "跨域检索评测 (deepfashion2_retrieval_test.py)"
    participant COCO as "pycocotools (COCO / COCOeval)"

    User->>Conv: "将 DeepFashion2 每图 JSON 标注转为 COCO JSON"
    User->>DetEval: "配置 annFile 与模型预测 resFile"
    DetEval->>COCO: "COCO(annFile) 与 cocoGt.loadRes(resFile)"
    loop "依次评测 bbox / keypoints / segm"
        DetEval->>COCO: "COCOeval(...).evaluate() -> accumulate() -> summarize()"
        COCO-->>User: "输出 AP/AR 指标"
    end
    User->>RetEval: "传入查询/图库真值与检测检索结果 JSON"
    RetEval->>RetEval: "按 IoU >= 0.5 匹配查询项并评估 Top-20 检索命中"
```

图依据：基于提交 `fdf5ac3` 下的 `evaluation/evaluation.md`、`evaluation/deepfashion2_to_coco.py`、`deepfashion2_api/PythonAPI/setup.py`、`deepfashion2_test.py` 与 `deepfashion2_retrieval_test.py` 整理。

## 工程实践

- **编译评测扩展**：进入 `deepfashion2_api/PythonAPI/` 后需执行 `python setup.py build_ext --inplace` 编译 `_mask.pyx`（注意仓库树中历史遗留了旧版 `.pyc` 与 `.so` 缓存文件，建议在现代 Python 环境下重新编译清理）。
- **脚本路径硬编码调整**：`deepfashion2_test.py` 中的 `annFile`/`resFile` 与 `deepfashion2_retrieval_test.py` 中的 `results_name`/`query_name`/`gallery_name` 为脚本内变量占位，运行前须修改为本地实际文件路径（且注意 `deepfashion2_retrieval_test.py` 第 1518 行存在上游笔误 `gellery_box`，调用前需确认）。
- **关键点类别切片规则**：`evaluation/evaluation.md` 明确指出评测时会根据模型预测的服饰类别只对比该类对应的关键点区间（例如裤装只评估第 169–182 号关键点），因此提交结果中必须同时包含预测类别。

## 局限

- 本页是对固定提交 `fdf5ac3235578f55867c882595a57532d19329ec` 的静态源码与文档核对，未填写外部申请表下载 DeepFashion2 图像数据包，也未编译 `pycocotools` Cython 模块运行评测。
- 仓库中不包含原始图像与标注压缩包，也未在仓库根目录放置 `LICENSE` 文件；数据获取受外部 Google Drive 链接与申请表单条款约束，不可未经授权用于商业用途。
- 代码与预编译二进制遗留自 Python 3.4/3.6（`distutils`）时代，现代 Python 3.12+ 环境编译 `_mask` 扩展需使用 `setuptools` 适配。

## 关联页面

- [robot-visual-perception](../methods/robot-visual-perception.md)
- [visual-representation-learning](../methods/visual-representation-learning.md)

## 参考来源

- [上游 GitHub](https://github.com/switchablenorms/DeepFashion2)
- [核对的 README](https://github.com/switchablenorms/DeepFashion2/blob/fdf5ac3235578f55867c882595a57532d19329ec/README.md)
- [评测说明 evaluation.md](https://github.com/switchablenorms/DeepFashion2/blob/fdf5ac3235578f55867c882595a57532d19329ec/evaluation/evaluation.md)
- [检测与分割评测脚本 deepfashion2_test.py](https://github.com/switchablenorms/DeepFashion2/blob/fdf5ac3235578f55867c882595a57532d19329ec/deepfashion2_api/PythonAPI/deepfashion2_test.py)
- [档案与版本信息](../../sources/repos/repo-switchablenorms-deepfashion2.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
