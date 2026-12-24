# CodePawl Open Robots GLB Viewer 官方实现

- **类型：** repo（Hugging Face Space）
- **链接：** <https://huggingface.co/spaces/codepawl/open-robots-glb-viewer>
- **版本：** [7e66592ceb40dc43499dff45730049674af7e1fe](https://huggingface.co/spaces/codepawl/open-robots-glb-viewer/tree/7e66592ceb40dc43499dff45730049674af7e1fe)
- **核对日期：** 2026-12-24
- **核对范围：** 固定提交的完整四文件 manifest，README、1708 行 index.html（含 CSS / HTML / JS、机器人实际运行分支及不启用的 KiCad 分支）、style.css；内嵌 ES module 提取后 node --check 通过。未独立启动浏览器渲染。
- **通读：** 已完成
- **开放状态：** 查看器实现公开，无独立代码许可文件；数据及逐模型许可证已发布；未见离线 URDF→GLB 转换器实现。

## 真实运行入口

| 部件 | 对应实现 |
|---|---|
| 配置 | index.html 的 PACK.repository 为 codepawl/open-robots-glb，base 默认指向 HF dataset resolve/main，可用 base 查询参数指定固定版本；importmap 使用 three.js 0.187.0。 |
| 加载和筛选 | fetch metadata.jsonl，JSON.parse 每行，renderChips / renderGrid / searchScore；点击卡片调用 openInspector(row)，按 tier 取 row.files。 |
| 解码与渲染 | GLTFLoader.loadAsync，MeshoptDecoder、KTX2Loader；WebGLRenderer / OrbitControls，BoundingSphere 自适应相机。Space 是 WebGL；README 的 WebGPU 是另一个使用示例。 |
| 运动交互 | collectJointHandles 遍历 userData.robot_joint 或 usdcraft_joint，保留 restQ/restP；最多 24 个 slider；continuous ±3.14，缺省限位 ±1.57；slider 暂停当前动画，沿局部轴作旋转或平移；reset 恢复初始节点变换。 |
| 动画 | AnimationMixer.clipAction(gltf.animations[0])，requestAnimationFrame 内按 delta 更新；并非动力学或实时控制周期。 |
| 碰撞展示 | loadCollisionOverlay 单独加载 collision GLB，替换 wireframe 材质；animate 只同步整体 Y 旋转，不逐关节同步 overlay，不能用此判断运动中的自碰撞。 |

查看器运行时直接读取准备好的 GLB，关节信息取自节点 extras，不读关节 sidecar 来驱动关节。普通用户卡片点击即可显示已发布模型，并没有 URDF 上传、转换、物理求解、力矩控制或机器人连接的运行入口。模型集打包流程按 [数据集原文](../datasets/open-robots-glb.md) 归纳，不能据此宣称转换器已公开。
