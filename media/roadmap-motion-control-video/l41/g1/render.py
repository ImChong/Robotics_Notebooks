"""独立运行 Blender，按 G1 的 URDF 刚体变换渲染两机位，另存接触点投影。"""

import hashlib
import json
import math
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Euler, Matrix, Vector

HERE = Path(__file__).resolve().parent
OUT = HERE / "cache"
PPO = HERE.parents[2] / "zero-to-ppo-video"
model = json.loads((PPO / "robots.json").read_text())["robots"]["g1"]
urdf = Path(os.environ.get("G1_URDF", PPO / "assets/robots/g1" / model["urdf"]))
if (
    hashlib.sha256(urdf.read_bytes()).hexdigest()
    != "c0ae739c640c3e2c00d1bdd8810b5d6e59601487bd1a3995859f9543269ee5c8"
):
    raise ValueError("G1 版本不匹配，请核对 robots.json 与 URDF")
robot = ET.parse(urdf).getroot()
links = {link.get("name"): link for link in robot.findall("link")}
feet = ["left_ankle_roll_link", "right_ankle_roll_link"]


def vector(elem, name="xyz"):
    return Vector(tuple(map(float, elem.get(name, "0 0 0").split())))


def origin(elem):
    pose = elem.find("origin")
    if pose is None:
        return Matrix.Identity(4)
    return Matrix.Translation(vector(pose)) @ Euler(vector(pose, "rpy"), "XYZ").to_matrix().to_4x4()


joints = {}
chain = {}
for joint in robot.findall("joint"):
    parent, child = joint.find("parent").get("link"), joint.find("child").get("link")
    name = joint.get("name")
    axis = None if joint.get("type") == "fixed" else vector(joint.find("axis"))
    joints[name] = parent, child, origin(joint), axis, joint.find("limit")
    chain[child] = name


def leg(foot):
    names = []
    while foot != "pelvis":
        name = chain[foot]
        names.append(name)
        foot = joints[name][0]
    return names[::-1]


def ik(pelvis, foot, target, q):
    """足底始终水平。逐轮计算 6 个转轴的几何雅可比，解出全部六维误差。"""
    names = leg(foot)
    for _ in range(25):
        frame = pelvis.copy()
        axes = []
        for name in names:
            _, _, offset, axis, _ = joints[name]
            frame = frame @ offset
            axes.append((frame.translation.copy(), frame.to_3x3() @ axis))
            frame = frame @ Matrix.Rotation(q[name], 4, axis)
        delta = target - frame.translation
        rot = frame.to_3x3()
        delta_rot = rot.transposed() - rot
        omega = Vector((delta_rot[2][1], delta_rot[0][2], delta_rot[1][0])) * 0.5
        if max(delta.length, omega.length) < 5e-7:
            return
        jac = np.array([(*axis.cross(frame.translation - pos), *axis) for pos, axis in axes]).T
        for name, change in zip(names, np.linalg.solve(jac, [*delta, *omega])):
            q[name] += float(np.clip(change, -0.25, 0.25))
    raise ValueError(f"足端 IK 未收敛 {foot} {delta} {omega}")


def smooth(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def pose(i):
    swing = smooth((i - 11) / 61)
    transfer = smooth((i - 72) / 47)
    pelvis = Matrix.Translation(
        (
            -0.019 + 0.043 * swing + 0.071 * transfer,
            0.095 - 0.095 * transfer,
            0.734 - 0.01 * transfer,
        )
    )
    q = {}
    for side, sign in [("left", 1), ("right", -1)]:
        for key, angle in {
            "hip_pitch": -0.39,
            "hip_roll": -0.14,
            "hip_yaw": 0.0,
            "knee": 0.76,
            "ankle_pitch": -0.37,
            "ankle_roll": 0.14,
            "shoulder_pitch": 0.07 + sign * (0.12 - 0.27 * swing) * (1 - transfer),
            "shoulder_roll": sign * 0.22,
            "elbow": 0.89,
        }.items():
            q[f"{side}_{key}_joint"] = angle
    q["waist_yaw_joint"] = 0.095 * (2 * swing - 1) * (1 - transfer)
    # 四个接触球的局部中心高度均为 -0.030 m，半径 0.005 m。
    ik(pelvis, feet[0], Vector((0, 0.091, 0.035)), q)
    ik(
        pelvis,
        feet[1],
        Vector(
            (
                -0.095 + 0.29 * swing,
                -0.091,
                0.035 + 0.076 * (1 - swing) + 0.035 * math.sin(math.pi * swing),
            )
        ),
        q,
    )
    frames = {"pelvis": pelvis}
    for name, (parent, child, offset, axis, limit) in joints.items():
        mat = frames[parent] @ offset
        if axis is not None:
            angle = q.get(name, 0.0)
            if not float(limit.get("lower")) <= angle <= float(limit.get("upper")):
                raise ValueError(f"{name} 在第 {i} 帧超限 {angle}")
            mat = mat @ Matrix.Rotation(angle, 4, axis)
        frames[child] = mat
    return frames


poses = [pose(i) for i in range(120)]
print("IK verified", flush=True)
if not bpy.app.background:
    raise RuntimeError("仅可在独立的 Blender 后台进程中运行")
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "CYCLES"
prefs = bpy.context.preferences.addons["cycles"].preferences
devices = prefs.get_devices_for_type("OPTIX")
if any(d.type == "OPTIX" for d in devices):
    prefs.compute_device_type = "OPTIX"
    for d in devices:
        d.use = d.type == "OPTIX"
    scene.cycles.device = "GPU"
    scene.cycles.denoiser = "OPTIX"
scene.cycles.use_denoising = True
scene.cycles.samples = int(os.environ.get("G1_SAMPLES", 26))
scene.cycles.max_bounces = 3
scene.cycles.diffuse_bounces = 2
scene.cycles.glossy_bounces = 2
scene.cycles.sample_clamp_indirect = 2
scene.render.use_persistent_data = True
scene.render.film_transparent = True
scene.render.resolution_percentage = 100
scene.render.resolution_x = scene.render.resolution_y = 900
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGBA"
scene.render.image_settings.compression = 12
scene.view_settings.view_transform = "AgX"
scene.view_settings.look = "AgX - Medium High Contrast"
scene.world = bpy.data.worlds.new("Studio")
scene.world.color = (0.14, 0.19, 0.27)


def material(name, color, metal, rough):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    shader = mat.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = (*color, 1)
    shader.inputs["Metallic"].default_value = metal
    shader.inputs["Roughness"].default_value = rough
    return mat


paint = material("ceramic", (0.66, 0.73, 0.78), 0.24, 0.3)
graphite = material("graphite", (0.018, 0.027, 0.044), 0.48, 0.28)
rubber = material("outsole", (0.038, 0.065, 0.086), 0.38, 0.34)
objects = {}
for name, link in links.items():
    vis = link.find("visual")
    if vis is None:
        continue
    stl = urdf.parent / vis.find("geometry/mesh").get("filename")
    bpy.ops.wm.stl_import(filepath=str(stl), forward_axis="Y", up_axis="Z")
    obj = bpy.context.object
    obj.name = name
    obj.data.materials.append(
        rubber
        if name in feet
        else graphite
        if vis.find("material").get("name") == "dark"
        else paint
    )
    objects[name] = obj, origin(vis)


def aim(obj, target):
    obj.rotation_euler = (Vector(target) - obj.location).to_track_quat("-Z", "Y").to_euler()


def area(name, pos, color, size, energy, z):
    light = bpy.data.lights.new(name, "AREA")
    light.energy = energy
    light.shape = "DISK"
    light.size = size
    light.color = color
    obj = bpy.data.objects.new(name, light)
    scene.collection.objects.link(obj)
    obj.location = pos
    aim(obj, (0, 0, z))


area("key", (1.65, -1.15, 2.1), (1, 0.94, 0.86), 1.25, 76, 0.8)
area("edge", (-0.87, 0.5, 1.52), (0.24, 0.65, 1), 0.85, 73, 0.75)
area("fill", (0.5, 0.9, 1.55), (0.49, 0.81, 1), 1.4, 32, 0.7)
area("feet", (0.21, -0.6, 0.18), (0.5, 0.83, 1), 0.38, 4.2, 0.08)
cam = bpy.data.objects.new("camera", bpy.data.cameras.new("lens"))
scene.collection.objects.link(cam)
scene.camera = cam
cam.data.type = "ORTHO"


def point(pt):
    p = world_to_camera_view(scene, cam, pt)
    return round(900 * p.x, 3), round(900 * (1 - p.y), 3)


def render(shot, i):
    frames = poses[i]
    for name, (obj, offset) in objects.items():
        obj.matrix_world = frames[name] @ offset
    t = smooth(i / 119)
    if shot == "hero":
        target = Vector((0.044 + 0.048 * t, 0.04, 0.634))
        eye = Vector((1.66 - 1.06 * t, -2.6, 0.89))
        cam.data.ortho_scale = 1.50 - 0.02 * t
    elif shot == "feet":
        target = Vector((-0.020 + 0.15 * smooth((i - 11) / 61), 0, 0.037))
        eye = Vector((3.0, -0.49, 2.25))
        cam.data.ortho_scale = 0.46
    else:
        target = Vector((0.13, 0, 0))
        eye = Vector((0, 0, 3))
        cam.data.ortho_scale = 0.47
    # 近景去掉远离脚底的遮挡物。顶视只保留脚部。
    for name, (obj, _) in objects.items():
        obj.hide_render = (shot == "top" and name not in feet) or (
            shot == "feet" and not any(k in name for k in ("ankle", "knee", "hip"))
        )
    cam.location = target + eye
    aim(cam, target)
    bpy.context.view_layer.update()
    path = OUT / "raw" / shot / f"{i:04}"
    path.parent.mkdir(exist_ok=True, parents=True)
    data = []
    for name in feet:
        points, gaps = [], []
        for sphere in links[name].findall("collision"):
            center = frames[name] @ vector(sphere.find("origin"))
            gap = center.z - float(sphere.find("geometry/sphere").get("radius"))
            gaps.append(gap)
            points.append(point(Vector((center.x, center.y, 0))))
        if min(gaps) < -1e-6 or (max(gaps) < 1e-6) != (name == feet[0] or i >= 72):
            raise ValueError(f"第 {i} 帧接触几何不一致 {name} {gaps}")
        data.append({"points": points, "gap": round(max(gaps), 7)})
    path.with_suffix(".json").write_text(json.dumps(data))
    scene.render.filepath = str(path.with_suffix(".png"))
    bpy.ops.render.render(write_still=True)


wanted = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
for n in [int(i) for i in wanted] or range(120):
    for view in ["hero", "feet"] + (["top"] if n == 119 else []):
        render(view, n)
