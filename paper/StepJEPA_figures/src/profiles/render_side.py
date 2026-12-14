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
G = json.load(open("views.json"))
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
    full = idx == "clamp"
    g = G[2 if full else int(idx)]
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
    if full:
        elev = 0.0
        cx = 0.0
        cy = 0.0
        cz = -0.14
        span = 1.6
    else:
        elev = math.radians(10)
        cx = 0.25
        cy = g["y"] - 0.11
        cz = -0.61 if int(idx) in (0, 1, 4) else -0.91
        span = 1.32
        front = paint("Cut face", (0.25, 0.343, 0.431), 0.85, 0)
        top = paint("Surface", (0.265, 0.324, 0.367), 0.83, 0)
        for a, b, z in g["spans"]:
            bpy.ops.mesh.primitive_cube_add(size=1, location=((a + b) * 0.5, cy + 0.48, (z - 2.5) * 0.5))
            item = bpy.context.object
            item.scale = (b - a, 0.96, z + 2.5)
            item.data.materials.append(front)
            item.data.materials.append(top)
            for poly in item.data.polygons:
                poly.material_index = int(poly.normal.z > 0.9)
    aim = Vector([cx, cy, cz])
    for pos, pow, size, col in [
        ((2, -3, 4.3), 340, 3.2, (1.0, 0.95, 0.88)),
        ((-3, -2, 1), 145, 2.4, (0.78, 0.87, 1.0)),
        ((-1, 2, 2.8), 320, 2.1, (0.83, 0.96, 1.0)),
    ]:
        bpy.ops.object.light_add(type="AREA", location=pos)
        l = bpy.context.object
        l.data.energy = pow * (1.0 if full else 0.74)
        l.data.color = col
        l.data.size = size
        l.rotation_euler = (aim - l.location).to_track_quat("-Z", "Y").to_euler()
    vec = Vector([0, -math.cos(elev), math.sin(elev)])
    bpy.ops.object.camera_add(location=aim + vec * 6)
    cam = bpy.context.object
    cam.rotation_euler = (-vec).to_track_quat("-Z", "Y").to_euler()
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = span
    s.camera = cam
    s.render.resolution_x = s.render.resolution_y = (1600 if full else 1152) if quality > 8 else 600
    s.render.resolution_percentage = 100
    s.render.filepath = str(Path("side" + idx + ".png").resolve())
    bpy.ops.render.render(write_still=True)


for n in sys.argv[2:]:
    render(n)
