# Exploring Artificial Intelligence（William Theisen）
- **核对范围：** 已抓取并核对 https://ai.williamtheisen.com/ 官方页面（`web_13a/extra_site_williamtheisen.txt`，41,309 字符）与 `wtheisen/nd-cse-30124@6c6db06`。
- **通读：** 已完成

> 来源归档

- **标题：** Exploring Artificial Intelligence
- **类型：** site（交互可视化 + 课程入口 + 阅读索引）
- **URL：** <https://ai.williamtheisen.com/>
- **作者：** William Theisen（圣母大学 University of Notre Dame）
- **课程站点：**
  - CSE 30124 Introduction to AI — <https://30124.williamtheisen.com/>
  - CSE 10124 Building ChatGPT — <https://10124.williamtheisen.com/>
- **课程仓库：**
  - <https://github.com/wtheisen/nd-cse-30124>
  - <https://github.com/wtheisen/nd-cse-10124>
- **入库日期：** 2026-09-14
- **一句话说明：** Notre Dame 教师维护的**交互式 AI 学习枢纽**：30+ 浏览器可视化（熵、KNN、决策树、神经网络、RL、Transformer 等）+ 两门本科课程站点 + 推荐阅读库。

## 开源核查（步骤 2.5，2026-09-14）

| 资源 | 状态 | 说明 |
|------|------|------|
| 主站与可视化 | **已开源/可访问** | GitHub Pages 托管；各 `*.html` 交互页可直接使用 |
| 课程材料 | **已开源** | `wtheisen/nd-cse-30124`、`nd-cse-10124` 含讲义/notebook 预览 |
| 后端服务 | **不适用** | 纯静态前端可视化，无训练集群 |

## 交互可视化目录（2026-09-14 页上链接）

| 主题 | 页面 |
|------|------|
| 搜索 / 博弈 | `astar.html`、`minimax.html` |
| 经典 ML | `knn.html`、`dtree.html`、`svm.html`、`naive-bayes.html`、`logistic-regression.html`、`clustering.html`、`pca.html` |
| 神经网络 | `perceptron.html`、`neural-network.html`、`backpropagation.html`、`cnn.html`、`rnn.html`、`transformer.html`、`attention.html` |
| 概率 / 信息论 | `entropy.html`、`cross-entropy.html`、`markov.html`、`bbn.html` |
| 深度学习专题 | `diffusion.html`、`bpe.html`、`rlhf.html`、`regularization.html`、`normalization.html` |
| 强化学习 | `reinforcement-learning.html` |
| 演示 | `mnist.html`、`expert.html`、`markov-babbler.html` |

## 对 wiki 的映射

- 主实体：[William Theisen AI 学习枢纽](../../wiki/entities/williamtheisen-ai-learning.md)
- 交叉：入门 RL/神经网络/Transformer 时可作交互教具；与机器人 wiki 主线为**基础 ML 补课**而非操纵评测
