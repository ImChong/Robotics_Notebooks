"""在 Blender 独立后台进程中按 URDF 关节链计算 PiPER 位姿。"""

import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Euler, Matrix, Vector

ROOT = Path(__file__).resolve().parent / "cache/piper"
urdf = ET.parse(ROOT / "urdf/piper_description.urdf")


def triple(e, attr):
    return Vector(tuple(float(k) for k in e.get(attr, "0 0 0").split()))


def origin(obj):
    e = obj.find("origin")
    if e is None:
        return Matrix.Identity(4)
    return (
        Matrix.Translation(triple(e, "xyz")) @ Euler(triple(e, "rpy"), "XYZ").to_matrix().to_4x4()
    )


def pose(frame):
    q = dict(
        joint1=math.radians(min(30, frame) * 3 if frame <= 30 else 0),
        joint2=math.pi / 2,
        joint3=-math.radians(75),
        joint4=0,
        joint5=0,
        joint6=math.radians((frame - 31) * 3 if 31 <= frame <= 61 else 0),
        joint7=0.033 if frame < 62 else 0.0033 * (72 - frame),
    )
    q["joint8"] = -q["joint7"]
    world = {"base_link": Matrix.Identity(4)}
    for joint in urdf.findall("joint"):
        T = world[joint.find("parent").get("link")] @ origin(joint)
        if joint.get("type") != "fixed":
            val = q[joint.get("name")]
            lim = joint.find("limit")
            assert float(lim.get("lower")) <= val <= float(lim.get("upper"))
            axis = triple(joint.find("axis"), "xyz")
            T = T @ (
                Matrix.Rotation(val, 4, axis)
                if joint.get("type") == "revolute"
                else Matrix.Translation(val * axis)
            )
        world[joint.find("child").get("link")] = T
    return world


if not bpy.app.background:
    raise RuntimeError("请使用 Blender --background")
bpy.ops.wm.read_factory_settings(use_empty=True)
s = bpy.context.scene
s.render.engine = "CYCLES"
prefs = bpy.context.preferences.addons["cycles"].preferences
devices = prefs.get_devices_for_type("OPTIX")
if any(d.type == "OPTIX" for d in devices):
    prefs.compute_device_type = "OPTIX"
    for d in devices:
        d.use = d.type == "OPTIX"
    s.cycles.device = "GPU"
    s.cycles.denoiser = "OPTIX"
s.cycles.use_denoising = True
s.cycles.samples = 24
s.cycles.max_bounces = 3
s.render.use_persistent_data = True
s.render.film_transparent = True
s.render.resolution_x = s.render.resolution_y = 900
s.render.resolution_percentage = 100
s.render.image_settings.color_mode = "RGBA"
s.view_settings.view_transform = "AgX"
s.view_settings.look = "AgX - Medium High Contrast"
s.world = bpy.data.worlds.new("Lab")
s.world.color = (0.13, 0.15, 0.20)
objs = {}
for link in urdf.findall("link"):
    v = link.find("visual")
    if v is None:
        continue
    mesh = ROOT / v.find("geometry/mesh").get("filename").split("piper_description/")[-1]
    bpy.ops.wm.stl_import(filepath=str(mesh), forward_axis="Y", up_axis="Z")
    name = link.get("name")
    ob = bpy.context.object
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    shader = mat.node_tree.nodes.get("Principled BSDF")
    color = (
        (0.042, 0.104, 0.32)
        if name in ("link1", "link4", "link6")
        else (0.05, 0.055, 0.07)
        if name in ("link7", "link8")
        else (0.62, 0.69, 0.82)
    )
    shader.inputs["Base Color"].default_value = (*color, 1)
    shader.inputs["Metallic"].default_value = 0.28
    shader.inputs["Roughness"].default_value = 0.34
    ob.data.materials.append(mat)
    objs[name] = ob, origin(v)


def place(name, data, pos, focus):
    obj = bpy.data.objects.new(name, data)
    s.collection.objects.link(obj)
    obj.location = pos
    obj.rotation_euler = (Vector(focus) - obj.location).to_track_quat("-Z", "Y").to_euler()
    return obj


for pos, power, col in [
    ((0.65, -1.0, 1.3), 38, (1, 0.96, 0.90)),
    ((-0.7, 0.4, 0.88), 28, (0.35, 0.65, 1)),
    ((0.2, 1, 0.55), 18, (0.68, 0.81, 1)),
]:
    l = bpy.data.lights.new("key", "AREA")
    l.energy = power
    l.size = 0.75
    l.color = col
    place("area", l, pos, (0.2, 0, 0.25))
cam = place("lens", bpy.data.cameras.new("lens"), (1.08, -1.74, 1.25), (0.185, 0.1, 0.268))
cam.data.type = "ORTHO"
cam.data.ortho_scale = 0.739
s.camera = cam
out = []
for i in range(73):
    world = pose(i)
    for name, (obj, T) in objs.items():
        obj.matrix_world = world[name] @ T
    bpy.context.view_layer.update()
    center = world["gripper_base"].translation
    if i in (0, 30, 61):
        expect = (0, 0.369, 0.369) if i == 30 else (0.369, 0, 0.369)
        assert (center - Vector(expect)).length < 0.001, center
    point = world_to_camera_view(s, cam, center)
    out.append([point.x, 1 - point.y])
    s.render.filepath = str(ROOT / f"{i:03}.png")
    bpy.ops.render.render(write_still=True)
(ROOT / "points.json").write_text(json.dumps(out))
