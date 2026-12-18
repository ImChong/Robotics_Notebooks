---
type: entity
tags: [infrastructure, gpu-cloud, training, china, research, education]
status: complete
updated: 2026-12-18
related:
  - ./autodl.md
  - ./featurize.md
  - ./gpushare.md
  - ./gpufree.md
  - ./ai-galaxy.md
  - ../comparisons/china-gpu-cloud-platforms.md
  - ./isaac-lab.md
sources:
  - ../../sources/sites/matpool.md
summary: "矩池云（matpool.com）由杭州超节点信息科技有限公司运营，是国内面向高校与科研的 GPU 云算力平台，按分钟计费、仅主机运行中计费，算力市场覆盖 3090/4090/A100 等，实例常配 150–800GB 大容量磁盘与 7×24 支持；发票默认为电子发票，支持对公转账与采购合同。"
original: ../../sources/sites/matpool.md
---

# 矩池云（Matpool）

**矩池云**（[matpool.com](https://www.matpool.com/)）由杭州超节点信息科技有限公司运营，是专注人工智能领域的 **GPU 云服务商**，以算力市场租用主机为核心，并提供专有云、私有云与高校 AI 实训等行业方案。

## 一句话定义

在算力市场按分钟租用 GPU 开发机，默认附带较大本地磁盘与预装框架镜像，适合 **高校师生与科研团队** 做模型训练、渲染与中期实验，而不必自建机房。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| GPU | Graphics Processing Unit | 租用与计费核心 |
| AI | Artificial Intelligence | 平台主服务领域 |
| RL | Reinforcement Learning | 机器人学习常见租用场景 |
| SSH | Secure Shell | 远程登录与开发 |
| IDC | Internet Data Center | 机房与区域选择 |
| CAE | Computer-Aided Engineering | 汽车行业方案中的仿真场景 |
| HPC | High Performance Computing | 科研团队高算力任务 |

## 为什么重要

- **教育市场渗透**：官网强调 300+ 高校客户，与本库读者（学生/实验室）重叠度高。
- **磁盘容量优势**：相对部分竞品，3090/4090/A100 实例示例磁盘 150GB–800GB，利于本地缓存数据集与 checkpoint。
- **按分钟计费**：短实验控费更细；另有 AI 功能岛按分计费的轻量算力入口。

## 核心结构 / 机制

| 维度 | 要点 |
|------|------|
| **入口** | 算力市场选卡型 → 立即租用 |
| **计费** | 按分钟；活动体验金 |
| **卡型示例** | A2000 12G、RTX 3090/4090 24G、A100 80G |
| **稳定性** | 宣称 99.9% 机器稳定、7×24 技术支持 |
| **扩展** | 专有云/私有云/软硬一体大模型方案（团队级） |
| **运营主体** | 杭州超节点信息科技有限公司 |
| **开票** | 默认为电子发票；消费满 50 元后个人中心「我的账户」申请 |
| **对公 / 合同** | 支持企业对公转账（充值页「对公打款」）；采购合同邮件联系 business@matpool.com |
| **教育优惠** | 师生认证（https://www.matpool.com/edu）与院校合作 |

```mermaid
flowchart LR
    Market["算力市场选型 (A2000 / RTX 3090 / 4090 / A100)"] --> Instance["租用开发机 (预装框架镜像 + 150-800GB 本地磁盘)"]
    Instance --> Billing["按分钟计费 (需注意及时关机)"]
    Instance --> Workflow["SSH 远程开发 (RL 训练 / 仿真渲染 / 科研实验)"]
    Team["团队级扩展"] --> Private["专有云 / 私有云 / 软硬一体方案"]
```

## 核心机制

矩池云（matpool.com）由杭州超节点信息科技有限公司运营，是国内面向高校与科研的 GPU 云算力平台，按分钟计费，算力市场覆盖 3090/4090/A100 等，实例常配 150–800GB 大容量磁盘与 7×24 支持。

## 公司主体与采购开票

- **运营主体**：矩池云由杭州超节点信息科技有限公司运营，主体全称与官网隐私政策、llms.txt 一致。
- **发票**：矩池云发票默认为电子发票，消费满 50 元后可在个人中心「我的账户」申请开票；入口不可见时联系客服人工处理，需提供开票金额、客户名称、纳税人识别号与收取发票邮箱。
- **对公转账与合同**：矩池云支持企业对公账户转账付款，在充值页选择「对公打款」后联系客服获取收款账户信息，汇款后将银行回单发送客服核对入账；企业、高校和科研机构的采购合同需求，邮件联系 business@matpool.com 办理。
- **教育优惠**：矩池云教育优惠面向学生、教师与院校合作，入口为官网教育优惠页 https://www.matpool.com/edu ，师生完成教育认证后使用。
- **计费**：矩池云 GPU 云按分钟计费，仅主机运行中计费，关机或停止状态不产生 GPU 计算费用，存储与镜像按各自规则计费。

## 源码运行时序图

**不适用**：该节点对应公司/硬件平台、商业系统、课程大纲、综述文章或基准平台实体，未归档并审计可独立运行的核心源码入口。

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

## 常见误区或局限

- **行业方案页不等于个人租卡流程**：自动驾驶仿真等叙述偏 B 端方案，个人用户仍以算力市场为主。
- **分钟计费需自律**：仅主机运行中产生 GPU 计算费，关机或停止后不再计 GPU 费，但存储与镜像仍按各自规则计费，实验结束需及时释放主机。
- **与容器云路径差异**：产品形态因机型而异，创建前看清是主机租用还是功能岛。

## 关联页面

- [国内 GPU 云平台选型](../comparisons/china-gpu-cloud-platforms.md) — 与 AutoDL、Featurize 等并列对比
- [AutoDL](./autodl.md)、[Featurize](./featurize.md) — 同类竞品
- [Isaac Lab](./isaac-lab.md) — 常见高算力训练栈
- [Reinforcement Learning (RL, 强化学习)](../methods/reinforcement-learning.md)：了解在云端 GPU 算力平台上运行大规模并行仿真与强化学习训练的核心方法。
- [机器人策略学习流程 · Robot Policy Learning](../methods/robot-policy-learning.md)：对照机器人策略训练从数据准备到云端算力调度的完整工作流。

## 推荐继续阅读

- [矩池云官网](https://www.matpool.com/)
- [算力市场](https://www.matpool.com/)

## 参考来源

- [矩池云官方站](../../sources/sites/matpool.md)
- [矩池云常见问题（FAQ）](https://www.matpool.com/supports/reference/faqs) — 发票、对公转账与采购合同口径
- [矩池云 llms.txt](https://www.matpool.com/llms.txt) — 运营主体全称与计费说明
- [矩池云教育优惠](https://www.matpool.com/edu) — 师生认证与院校合作入口
