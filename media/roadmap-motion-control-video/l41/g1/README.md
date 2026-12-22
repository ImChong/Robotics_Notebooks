# L4.1 · G1 接触几何镜头

采用[图库中的 Unitree G1](https://imchong.github.io/Robot_Description_Gallery_Online/web/#robot=g1)，与[零基础篇清单](../../../zero-to-ppo-video/robots.json)共用 [29 关节版 URDF](https://github.com/unitreerobotics/unitree_ros/blob/daadf41ee9afce8f90fdc09a98506012691fa122/robots/g1_description/g1_29dof_rev_1_0.urdf) 和 35 个 STL。模型按上游 [BSD-3-Clause](https://github.com/unitreerobotics/unitree_ros/blob/daadf41ee9afce8f90fdc09a98506012691fa122/LICENSE) 提供，版权归 Unitree Robotics。仓库只收录脚本。

## 复现

在当前目录运行。使用独立的 Blender 5.3.1 后台进程，接触标注另需 Python 3 与 Pillow。已有同一版本资产时，设环境变量 `G1_URDF` 为 URDF 绝对路径即可跳过下载。保持相邻的 `meshes/` 目录结构。

```sh
python3 ../../../zero-to-ppo-video/fetch_robots.py g1
blender --background --factory-startup --python-exit-code 1 --python render.py
python3 contact.py
```

预览时，可给 Blender 命令追加 `-- 0 45 72 119`，再执行 `python3 contact.py 0 45 72 119`。生成的透明图层为 `cache/hero/0000.png` 至 `0119.png` 和相同编号的 `cache/feet/`，尺寸均为 900 × 900。第 119 帧额外输出 `cache/top.png`，从正上方看双足。原始渲染和相机投影坐标保存在 `cache/raw/`。

## 如何读画面

- 0–11 帧为左脚单支撑，12–71 帧右脚前摆，72 帧右脚触地，72–119 帧骨盆移向两足之间。近景正面看机器人，画面左侧是它的右脚。
- 两个机位共享同一组关节角。脚底保持水平，六自由度腿通过逆运动学求解，逐帧检查关节限位和足底碰撞球到水平地面的间隙。每只脚四个接触球取自 URDF 的 `*_ankle_roll_link`，球半径为 5 mm。接触判定容差为 1 微米。
- 青点为接地球的最低点，青色区域为这些点的凸包。双支撑时部分点位于凸包内部。连杆遮挡处也保留标注，便于看清同一平面上的完整关系。
- 本段演示接触几何。骨盆轨迹与摆脚轨迹为教学设定，未求解地面反力、压力中心、零力矩点或动态稳定性。不要将此动作直接发送给实机。
