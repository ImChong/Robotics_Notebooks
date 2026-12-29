# GenieDrive：Towards Physics-Aware Driving World Model with 4D Occupancy Guided Video Generation

- **原文：** <https://arxiv.org/pdf/2512.12751v1>（2025-12-14 UTC）
- **会议：** CVPR 2026；[会议海报入口](https://cvpr.thecvf.com/virtual/2026/poster/36900)；[CVF 接收版 PDF](https://openaccess.thecvf.com/content/CVPR2026/papers/Yang_GenieDrive_Towards_Physics-Aware_Driving_World_Model_with_4D_Occupancy_Guided_CVPR_2026_paper.pdf)
- **作者：** Zhenya Yang、Zhe Liu、Yuxiang Lu、Liping Hou、Chenxuan Miao、Siyi Peng、Bailan Feng、Xiang Bai、Hengshuang Zhao
- **机构：** 香港大学（HKU）、华为诺亚方舟实验室（Huawei Noah's Ark Lab）、华中科技大学（HUST）
- **项目页：** <https://huster-yzy.github.io/geniedrive_project_page/>
- **代码：** <https://github.com/Huster-YZY/GenieDrive>
- **通读：** 已完成
- **核对范围：** arXiv v1 完整 20 页，正文 §§1–5、表1–5、公式与图注、补充 §§6–11、表6–7及图6–13。CVF 接收版索引的页 35680–35687、方法公式与表4–5等关键值交叉核对；CVF 原 PDF/正式补充件直读返回403，会议海报入口 robots 限制，未取得正式接收版全文逐页比对，IEEE 最终版未核实。当前以可完整访问的 arXiv v1 与 CVF 索引交叉核对，不声称完成正式版本全文核读。引用文献未逐条打开，原视频未全部观看。
- **入库日期：** 2026-12-29

## 方法

4D occupancy 指随时间变化的语义三维体素，不是由 RGB 直接生成的视频。Occ3D-nuScenes 200×200×16 以3D卷积降至50×50×4×64；沿三轴用可学习 token/Transformer 投影、拼接为 50×58×64，比既有 50×50×128 特征所需元素数58%。解码时三平面广播相乘、加位置编码及卷积恢复占用；VAE CE+Lovász softmax+KL。历史4帧与控制条件输入自回归预测模块，MCA 先让 occupancy queries 读取控制，再 self-attention，再让控制读取 occupancy，并引入变换监督；后续空间时间块把历史特征沿通道拼接并投影。先冻结 VAE 学 latent，再联合优化以提高预报；不是整个占用与视频生成器同时端到端训练。

占用经 splatting 投至六相机语义图，Wan2.1-1.3B 流匹配视频网络读取条件和初帧；同一高度跨相机横向 attention，再对新 attention 输出做逐组 z-score 到原特征统计量的映射，稳定微调。视频输出分辨率6×256×512、12Hz 内容频率。通过预报占用或外部 GT/编辑/CARLA 占用均能提供渲染条件，不包含显式接触动力学/车辆模型证明。

## 实验

nuScenes 700 train、150 val；Occ3D 2 Hz。4帧历史预测未来6帧（三秒）。

| 指标 | I²-World | GenieDrive |
|---|---:|---:|
| 1/2/3s mIoU | 47.62/38.58/32.98 | 50.47/41.47/35.83 |
| 平均 forecasting mIoU | 39.73 | 42.59 |
| 平均 forecasting IoU | 49.80 | 51.80 |
| 占用推理 FPS | 37.04 | 41.38 |
| 参数（含 VAE） | 22.71M | 3.47M |

7.2% 是 42.59/39.73−1（+2.86pp）；IoU +2pp（相对4.0%）。4–6s 平均 mIoU 25.49→27.33；6s 23.66，均非准确长期预测。表3 w/o MCA 38.96、w/o E2E 39.79、w/o CR 39.09，相比完整42.59。联合微调第16 epoch forecasting mIoU 峰值42.59，重建从86.15降70.07；到24为67.89/42.43，不能将预训练VAE重建86.15和最终 forecasting checkpoint 当同一组数。VAE 210 epoch/dropout0.5/6h 8 L40；冻结预测48 epoch后联合24 epoch。

| 视频模型 | 帧数 | FVD↓ | mIoU↑ | mAP↑ |
|---|---:|---:|---:|---:|
| UniScene | 8 | 70.52 | 21.75 | 10.32 |
| GenieDrive-S | 8 | 55.93 | 31.00 | 21.23 |
| GenieDrive-M | 37 | 98.06 | 31.44 | 19.84 |
| GenieDrive-L | 81 | 92.78 | 31.03 | 18.89 |
| GenieDrive-L rollout | 241 | 137.25 | 31.03 | 18.89 |
| MagicDrive-V2 | 241 | 94.84 | 20.40 | 18.17 |

20.7% FVD 减少来自同8帧 UniScene 比较；241帧 FVD反而比 MagicDrive-V2 94.84高，条件（Occ vs BEV+Box）、分辨率不同。表5 M：去 MVA FVD120.16、去 normalization 212.67、完整98.06。作者报告单 GPU 视频生成平均4.36秒/帧、11.72GB VRAM，两个阶段总一周8 GPU（3+4日）；41.38FPS是占用网络吞吐，12Hz是合成视频时标，不是实时视频生成。CARLA 到照片样式、对象插入/删除和方向控制是作者定性演示；未做真实道路闭环驾驶控制和安全验收。

- [知识节点](../../wiki/entities/paper-geniedrive.md)
