# OpenCV 4.12.0 针孔模型及手眼标定

- **官方快照：** [OpenCV 4.12.0，49486f61](https://github.com/opencv/opencv/tree/49486f61fb25722cbcf586b7f4320921d46fb38e)。
- **通读：** 已完成
- **核对范围：** [calib3d.hpp](https://github.com/opencv/opencv/blob/49486f61fb25722cbcf586b7f4320921d46fb38e/modules/calib3d/include/opencv2/calib3d.hpp) 针孔内外参公式及完整手眼接口条目；[calibration_handeye.cpp](https://github.com/opencv/opencv/blob/49486f61fb25722cbcf586b7f4320921d46fb38e/modules/calib3d/src/calibration_handeye.cpp#L724-L822) 入口函数。未核对整个 calib3d，也未运行实机标定。
- **核对要点：** 外参把世界点换到相机系。手眼入口检查测量数、统一旋转表达并填入齐次矩阵后按方法分派；采样同步与逐帧复合不由求解器完成。
