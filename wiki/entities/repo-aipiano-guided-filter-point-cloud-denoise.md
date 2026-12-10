---
type: entity
status: complete
project_id: repo-aipiano-guided-filter-point-cloud-denoise
updated: '2026-12-10'
tags:
- repo
- github
summary: aipiano/guided-filter-point-cloud-denoise 的独立仓库级详情；基于 Open3D 与 NumPy 的 3D 点云引导滤波去噪单脚本实现。
code: https://github.com/aipiano/guided-filter-point-cloud-denoise
repository_owner: aipiano
original:
- ../../sources/repos/repo-aipiano-guided-filter-point-cloud-denoise.md
sources:
- ../../sources/repos/repo-aipiano-guided-filter-point-cloud-denoise.md
related:
- ../methods/robot-visual-perception.md
- ../methods/visual-representation-learning.md
---

# guided-filter-point-cloud-denoise 仓库详情 | aipiano/guided-filter-point-cloud-denoise

## 一句话定义

`aipiano/guided-filter-point-cloud-denoise` 是感知与视觉估计导航下的独立单脚本项目，基于 Open3D 与 NumPy 将 2D 引导滤波（Guided Filter）思想推广到三维点云的局部邻域去噪。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| 3D | Three-Dimensional | 三维空间坐标点云表示 |
| PLY | Polygon File Format | 点云与三维网格存储格式（示例文件 `bun_zipper.ply`、`dragon_vrip.ply`） |
| KD-Tree | K-Dimensional Tree | `KDTreeFlann` 使用的 k 维空间索引，用于半径近邻检索 |
| API | Application Programming Interface | 依赖库（Open3D）对外暴露的调用接口 |

## 为什么重要

在机器人深度感知（RGB-D 或激光雷达近景重建）中，点云常带有高频测量噪声，直接做双边滤波或体素下采样容易导致表面细节模糊。该仓库以不到 50 行核心 Python 代码给出了三维点云自引导滤波的最小可复现算子：在每个点的半径邻域内将输入点自身作为引导，用正则化局部协方差矩阵区分平坦区域与尖锐几何特征，适合作为点云预处理模块教学或轻量算法原型。

## 核心机制与资料入口

仓库结构极简，仅包含入口脚本 `main.py`、示例模型（`data/bun_zipper.ply`、`data/dragon_vrip.ply`）和结果示意图（`img/`）。核心算法在 `main.py` 的 `guided_filter(pcd, radius, epsilon)` 中实现：

- **邻域构建**：基于 `o3d.KDTreeFlann(pcd)` 对每个点执行 `search_radius_vector_3d(pcd.points[i], radius)`；若邻域点数 `k < 3`，则跳过该点以避免奇异协方差。
- **局部线性滤波**：对邻域点集计算三维均值 `mean` 与 $3\times 3$ 协方差矩阵 `cov`，通过正则项 `epsilon * np.eye(3)` 求逆得到线性增益 `A = cov @ inv(cov + epsilon * I)` 与偏移 `b = mean - A @ mean`，输出滤波点 `A @ points[i] + b`。当某方向方差远小于 `epsilon` 时，点向局部均值收缩（去噪）；当方差远大于 `epsilon`（如棱边或特征面）时，`A` 趋近单位阵，保留几何结构。
- **多轮迭代**：`main()` 中先调用 `add_noise(pcd, 0.004)` 叠加高斯噪声，再连续执行两次 `guided_filter(pcd, 0.01, 0.1)` 并可视化结果。

### 项目流程

```mermaid
flowchart LR
    Load["读取 PLY 点云<br/>data/bun_zipper.ply"] --> Noise["add_noise(pcd, 0.004)<br/>叠加高斯噪声"]
    Noise --> Tree["构建 KDTreeFlann<br/>半径检索 radius=0.01"]
    Tree --> Cov["计算邻域 mean 与 3x3 cov<br/>求解 A 与 b"]
    Cov --> Update["更新点坐标 A*p + b<br/>重复滤波 2 次"]
    Update --> Vis["o3d.draw_geometries 可视化"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant CLI as "python main.py"
    participant Main as "main()"
    participant O3D as "Open3D (o3d)"
    participant GF as "guided_filter(pcd, radius, epsilon)"

    CLI->>Main: "启动脚本 (__main__)"
    Main->>O3D: "o3d.read_point_cloud('./data/bun_zipper.ply')"
    Main->>Main: "add_noise(pcd, 0.004) 写入噪声"
    loop 连续执行 2 次
        Main->>GF: "guided_filter(pcd, 0.01, 0.1)"
        GF->>O3D: "o3d.KDTreeFlann(pcd)"
        loop 遍历每个点 i
            GF->>O3D: "kdtree.search_radius_vector_3d(p_i, radius)"
            GF->>GF: "计算 mean, cov, A=cov@(cov+eps*I)^-1, b"
        end
        GF->>O3D: "o3d.Vector3dVector(points_copy) 更新 pcd.points"
    end
    Main->>O3D: "o3d.draw_geometries([pcd])"
```

图依据：`main.py`（`main`、`guided_filter`、`add_noise`）。

## 工程实践

- **Open3D 版本兼容性**：`main.py` 使用旧版 Open3D 顶层接口（`o3d.read_point_cloud`、`o3d.KDTreeFlann`、`o3d.Vector3dVector`、`o3d.draw_geometries`）；在现代 Open3D（0.8+）中需改为 `o3d.io.read_point_cloud`、`o3d.geometry.KDTreeFlann`、`o3d.utility.Vector3dVector` 与 `o3d.visualization.draw_geometries` 方可运行。
- **性能与均匀性权衡**：`guided_filter` 采用 Python `for` 循环逐点做 $3\times 3$ 求逆，且 `main.py` 注释指出多次迭代虽能显著降噪，但可能导致表面点分布不均，实际工程中常需配合体素重采样或向量化/C++ 加速。
- **无依赖与配置声明**：仓库未提供 `requirements.txt` 或命令行参数解析，输入路径与参数（`radius=0.01`、`epsilon=0.1`）均硬编码在 `main.py` 中。

## 局限

- 本页基于提交 `ea31eeb` 的静态源码与 README 核对，未安装旧版 Open3D 运行脚本或对不同点云密度与传感器噪声分布做定量评测。
- **许可证缺失**：仓库未包含 `LICENSE` 文件，GitHub 元数据亦未声明开源许可（`license: None`），外部项目复用或商用前需先联系原作者确认授权。

## 关联页面

- [robot-visual-perception](../methods/robot-visual-perception.md)
- [visual-representation-learning](../methods/visual-representation-learning.md)

## 参考来源

- [上游 GitHub](https://github.com/aipiano/guided-filter-point-cloud-denoise)
- [核对的 README](https://github.com/aipiano/guided-filter-point-cloud-denoise/blob/ea31eeb905d261712c52f91a7411737b2cfea6ea/README.md)
- [main.py](https://github.com/aipiano/guided-filter-point-cloud-denoise/blob/ea31eeb905d261712c52f91a7411737b2cfea6ea/main.py)
- [档案与版本信息](../../sources/repos/repo-aipiano-guided-filter-point-cloud-denoise.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
