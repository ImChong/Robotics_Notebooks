# RGB-D Camera Projection and Depth Alignment 一手资料归档

- **原文：** [作者或项目维护方资料](https://dev.realsenseai.com/docs/projection-in-intel-realsense-sdk-20)
- **核对范围：** RealSense 官方投影、反投影、外参与深度单位文档。这里的原文范围是命名章节或文档页面，不表示已阅完整课程或教材。
- **通读：** 已完成

用内参把像素和有效深度反投影到深度传感器坐标系；不同光心要先用刚体外参再投到彩色像素，不能简单按相同下标拼接。

对 wiki 的映射：[RGB-D 相机投影与深度对齐](../../wiki/concepts/rgbd-camera-model.md)。
