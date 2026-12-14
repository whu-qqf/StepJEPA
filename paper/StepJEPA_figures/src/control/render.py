"""Render orthographic views from a saved StepJEPA rollout using Cycles."""

import json
import math
import os
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

os.chdir(Path(__file__).resolve().parent)
G = np.load("../architecture/geometry.npz")
quality = int(sys.argv[1])
meta = np.load("../challenge/meta.npz")
links = list(meta["bodies"])
meshes = np.load("../challenge/robot.npz")


def paint(name, color, gloss=0.42, metal=0.06):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    sh = m.node_tree.nodes.get("Principled BSDF")
    for k, val in [("Base Color", (*color, 1)), ("Roughness", gloss), ("Metallic", metal)]:
        sh.inputs[k].default_value = val
    return m


def obj(name, v, f, ma, smooth=False):
    me = bpy.data.meshes.new(name)
    me.from_pydata(v, [], f)
    me.update()
    if smooth:
        me.polygons.foreach_set("use_smooth", np.ones(len(f), dtype=bool))
    ob = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(ob)
    ob.data.materials.append(ma)
    return ob


def render(idx):
    full = True
    g = dict(xyz=G["xyz" + idx], quat=G["q" + idx])
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.render.engine = "CYCLES"
    s.cycles.samples = quality
    s.cycles.use_denoising = True
    s.render.threads_mode = "FIXED"
    s.render.threads = 20
    s.cycles.max_bounces = 4
    s.render.film_transparent = True
    s.render.image_settings.file_format = "PNG"
    s.render.image_settings.color_mode = "RGBA"
    s.view_settings.view_transform = "Standard"
    s.world = bpy.data.worlds.new("White")
    s.world.use_nodes = True
    bg = s.world.node_tree.nodes["Background"]
    bg.inputs[0].default_value = (0.82, 0.91, 1, 1)
    bg.inputs[1].default_value = 0.53
    dark = paint("Carbon", (0.016, 0.028, 0.049), 0.27, 0.22)
    teal = paint("Teal", (0.006, 0.275, 0.26), 0.31, 0.25)
    sole = paint("Sole", (0.028, 0.058, 0.079), 0.35, 0.11)
    gray = paint("Slate", (0.065, 0.106, 0.154), 0.32, 0.18)
    for j, (path, link, _, _) in enumerate(json.load(open("../challenge/robot.json"))):
        i = links.index(link)
        if "/visuals/" not in path or (not full and i > 19):
            continue
        vv, ids = np.unique(meshes["v%d" % j].round(6), axis=0, return_inverse=True)
        ff = ids[meshes["i%d" % j].reshape(-1, 3)]
        ma = (
            dark
            if j in (0, 2, 8, 14, 15, 17, 18, 19, 27, 23, 24, 25, 26, 31, 32, 33, 34)
            else sole
            if j in (7, 13)
            else teal
        )
        if not full and j in (2, 3, 4, 5, 6):
            ma = gray
        item = obj(link, vv.tolist(), ff.tolist(), ma, True)
        item.matrix_world = (
            Matrix.Translation(Vector(g["xyz"][i]))
            @ Quaternion(g["quat"][i]).normalized().to_matrix().to_4x4()
        )
    # Surrounding terrain cropped in the torso yaw frame.
    top = paint("Treads", (0.385, 0.44, 0.475), 0.72, 0)
    wall = paint("Recess", (0.16, 0.229, 0.29), 0.86, 0)
    edge = paint("Cut", (0.255, 0.342, 0.427), 0.8, 0)
    bounds = [-1.005, 0.982, -0.410, 0.460, -1.085]
    # Align crop edges with the tread grid in the recorded torso frame.
    recording = np.load("../architecture/selected.npz")
    w, x, y, z = recording["pose"][int(idx), links.index("torso_link"), 3:]
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    co, si = math.cos(yaw), -math.sin(yaw)
    rot = np.array([[co, -si, 0], [si, co, 0], [0, 0, 1]])
    tr = G["v" + idx][G["f" + idx]] @ rot
    V = []
    F = []
    M = []

    def add(poly, ma):
        m = len(V)
        V.extend(poly)
        for i in range(1, len(poly) - 1):
            F.append((m, m + i, m + i + 1))
            M.append(ma)

    for tri in tr:
        n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
        if np.linalg.norm(n) < 1e-9:
            continue
        poly = list(tri)
        for axis, b, sign in [
            (0, bounds[0], 1),
            (0, bounds[1], -1),
            (1, bounds[2], 1),
            (1, bounds[3], -1),
            (2, bounds[4], 1),
        ]:
            clipped = []
            for u, v in zip(poly, poly[1:] + poly[:1]):
                a = (u[axis] - b) * sign
                z = (v[axis] - b) * sign
                if a >= 0:
                    clipped.append(u)
                if a * z < 0:
                    clipped.append(u + (v - u) * a / (a - z))
            poly = clipped
            if len(poly) < 3:
                break
        if len(poly) < 3:
            continue
        topface = n[2] > 0.7 * np.linalg.norm(n)
        add(poly, int(not topface))
        if topface:
            for u, v in zip(poly, poly[1:] + poly[:1]):
                if any(
                    abs(u[i // 2] - b) < 1e-6 and abs(v[i // 2] - b) < 1e-6
                    for i, b in enumerate(bounds[:4])
                ):
                    add([u, [*u[:2], bounds[-1]], [*v[:2], bounds[-1]], v], 2)
    tile = obj("Ground", (np.asarray(V) @ rot.T).tolist(), F, top)
    tile.data.materials.append(wall)
    tile.data.materials.append(edge)
    for f, mi in zip(tile.data.polygons, M):
        f.material_index = mi
    # Continuous recording of each pose, no inverse kinematics.
    elev = math.radians(25)
    az = math.radians(-62)
    aim = Vector([0.04, 0, -0.487])
    for pos, pow, size, col in [
        ((2, -3, 4.3), 335, 3.2, (1.0, 0.95, 0.88)),
        ((-3, -2, 1), 145, 2.4, (0.78, 0.87, 1.0)),
        ((-1, 2, 2.8), 220, 2.1, (0.83, 0.96, 1.0)),
    ]:
        bpy.ops.object.light_add(type="AREA", location=pos)
        l = bpy.context.object
        l.data.energy = pow
        l.data.color = col
        l.data.size = size
        l.rotation_euler = (aim - l.location).to_track_quat("-Z", "Y").to_euler()
    vec = Vector([math.cos(az) * math.cos(elev), math.sin(az) * math.cos(elev), math.sin(elev)])
    bpy.ops.object.camera_add(location=aim + vec * 6)
    cam = bpy.context.object
    cam.rotation_euler = (-vec).to_track_quat("-Z", "Y").to_euler()
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = 2.32
    s.camera = cam
    s.render.resolution_x = 1440 if quality > 8 else 640
    s.render.resolution_y = round(s.render.resolution_x / 1.11)
    s.render.resolution_percentage = 100
    s.render.filepath = str(Path("g1.png").resolve())
    bpy.ops.render.render(write_still=True)


for n in sys.argv[2:]:
    render(n)
