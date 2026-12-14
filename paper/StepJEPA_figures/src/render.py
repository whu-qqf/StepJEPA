"""Cycles renderer for recorded StepJEPA first episodes; no interpolation."""

import json
import math
import os
import sys
from pathlib import Path

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Quaternion, Vector

D = Path(__file__).resolve().parent
os.chdir(D)
name = sys.argv[1]
c = json.load(open("shots.json"))[name]
e = c["env"]
steps = c["steps"]
ref = c["ref"]
folder = Path(c["folder"])
m = np.load(folder / "meta.npz")
a = np.load(folder / "frames.npz")
dt = float(m["dt"])
origin = m["origins"][e].copy()
origin[2] = 0
B = list(m["bodies"])
pose = a["pose"][:, c.get("packed", e)].copy()
pose[..., :3] -= origin
done = a["done"][:, c.get("packed", e)]
last = int(np.flatnonzero(done.any(1))[0])
assert done[last, 0] and not done[last, 1:3].any() and max(steps) * 2 <= last
bpy.ops.wm.read_factory_settings(use_empty=True)
s = bpy.context.scene
s.render.engine = "CYCLES"
s.cycles.samples = int(sys.argv[3])
s.cycles.adaptive_threshold = 0.014
s.cycles.use_denoising = True
s.cycles.max_bounces = 4
s.cycles.diffuse_bounces = 2
s.cycles.transparent_max_bounces = 56
s.render.threads_mode = "FIXED"
s.render.threads = 22
s.render.resolution_x = int(sys.argv[2])
s.render.resolution_y = round(int(sys.argv[2]) / c["aspect"])
s.render.resolution_percentage = 100
s.render.image_settings.file_format = "PNG"
s.render.image_settings.color_mode = "RGB"
s.view_settings.view_transform = "Standard"
s.world = bpy.data.worlds.new("Softbox")
s.world.use_nodes = True
bg = s.world.node_tree.nodes.get("Background")
bg.inputs[0].default_value = (0.813, 0.9, 1, 1)
bg.inputs[1].default_value = 0.51
nw = s.world.node_tree
sky = nw.nodes.new("ShaderNodeBackground")
sky.inputs[0].default_value = (1, 1, 1, 1)
mix = nw.nodes.new("ShaderNodeMixShader")
nw.links.new(nw.nodes.new("ShaderNodeLightPath").outputs["Is Camera Ray"], mix.inputs[0])
nw.links.new(bg.outputs[0], mix.inputs[1])
nw.links.new(sky.outputs[0], mix.inputs[2])
nw.links.new(mix.outputs[0], nw.nodes.get("World Output").inputs[0])


def mat(n, col, metal=0, r=0.68, opacity=1):
    mm = bpy.data.materials.new(n)
    mm.use_nodes = True
    t = mm.node_tree
    nodes = t.nodes
    bs = nodes.get("Principled BSDF")
    for k, v in (("Base Color", (*col, 1)), ("Metallic", metal), ("Roughness", r)):
        bs.inputs[k].default_value = v
    if opacity < 1:
        transparent = nodes.new("ShaderNodeBsdfTransparent")
        mix = nodes.new("ShaderNodeMixShader")
        mix.inputs[0].default_value = opacity
        t.links.new(transparent.outputs[0], mix.inputs[1])
        t.links.new(bs.outputs[0], mix.inputs[2])
        path = nodes.new("ShaderNodeLightPath")
        test = nodes.new("ShaderNodeMath")
        test.operation = "GREATER_THAN"
        t.links.new(path.outputs["Transparent Depth"], test.inputs[0])
        test.inputs[1].default_value = 0.5
        select = nodes.new("ShaderNodeMixShader")
        t.links.new(test.outputs[0], select.inputs[0])
        t.links.new(mix.outputs[0], select.inputs[1])
        t.links.new(transparent.outputs[0], select.inputs[2])
        t.links.new(select.outputs[0], nodes.get("Material Output").inputs[0])
    return mm


def mesh(n, v, f):
    me = bpy.data.meshes.new(n)
    me.from_pydata(v.tolist(), [], f.tolist())
    me.update()
    return me


def ob(n, me, ma):
    o = bpy.data.objects.new(n, me)
    s.collection.objects.link(o)
    if not me.materials:
        me.materials.append(ma)
    o.material_slots[0].link = "OBJECT"
    o.material_slots[0].material = ma
    return o


t = np.load(folder / "floor.npz")
v = t["v0"] - origin
f = t["i0"].reshape(-1, 3)
mid = v[f].mean(1)
f = f[(abs(mid[:, 0]) < 4.001) & (abs(mid[:, 1]) < 4.001)]
i, k = np.unique(f.flatten(), return_inverse=True)
v = v[i]
f = k.reshape(-1, 3)
if "clip" in c:
    # Section cut only for the illustration; retain the recorded surface triangles.
    bounds = c["clip"]
    V = []
    F = []
    tri = v[f]
    take = np.ones(len(f), bool)
    for axis, edge, sign in [
        (0, bounds[0], 1),
        (0, bounds[1], -1),
        (1, bounds[2], 1),
        (1, bounds[3], -1),
        (2, bounds[4], 1),
    ]:
        take &= np.max((tri[:, :, axis] - edge) * sign, axis=1) > 0
    for tr in tri[take]:
        poly = list(tr.astype(float))
        for axis, edge, sign in [
            (0, bounds[0], 1),
            (0, bounds[1], -1),
            (1, bounds[2], 1),
            (1, bounds[3], -1),
            (2, bounds[4], 1),
        ]:
            flat = []
            for v1, v2 in zip(poly, poly[1:] + poly[:1]):
                a1 = (v1[axis] - edge) * sign
                a2 = (v2[axis] - edge) * sign
                if a1 >= 0:
                    flat.append(v1)
                if a1 * a2 < 0:
                    flat.append(v1 + (v2 - v1) * a1 / (a1 - a2))
            poly = flat
        if len(poly) < 3:
            continue
        j = len(V)
        V.extend(poly)
        for i in range(1, len(poly) - 1):
            F.append([j, j + i, j + i + 1])
        for l, r in zip(poly, poly[1:] + poly[:1]):
            if abs(l[0] - r[0]) + abs(l[1] - r[1]) < 1.0e-6:
                continue
            if any(
                abs(l[axis] - k) < 1e-6 and abs(r[axis] - k) < 1e-6
                for axis, k in enumerate(bounds[:4])
                for axis in [axis // 2]
            ):

                def low(x):
                    return (
                        max(bounds[4], min(1.215, (x + 3.08) * 0.623 - 0.321))
                        if c.get("float")
                        else bounds[4]
                    )

                j = len(V)
                V.extend([l, [l[0], l[1], low(l[0])], [r[0], r[1], low(r[0])], r])
                F.extend([[j, j + 1, j + 2], [j, j + 2, j + 3]])
    v = np.array(V)
    f = np.array(F)
if c.get("float"):
    # Orthogonal stair section from the recorded mesh, keeping just the upper envelope in the cut.
    a0 = np.load(folder / "floor.npz")
    u = a0["v0"] - origin
    tri = u[a0["i0"].reshape(-1, 3)]
    x0, x1, y0, y1, basez = c["clip"]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    tr = tri[
        (normal[:, 2] > 0)
        & (tri[:, :, 1].min(1) < 0)
        & (tri[:, :, 1].max(1) > 0)
        & (tri[:, :, 0].min(1) < x1)
        & (tri[:, :, 0].max(1) > x0)
    ]
    cuts = sorted(set([x0, x1] + [float(t) for t in tr[:, :, 0].flatten() if x0 < t < x1]))
    V = []
    F = []

    def quad(pts):
        n = len(V)
        V.extend(pts)
        F.extend([[n, n + 1, n + 2], [n, n + 2, n + 3]])

    prev = None

    def under(x):
        return max(basez, min(1.24, (x + 3.08) * 0.63 - 0.332))

    for x0a, x1a in zip(cuts, cuts[1:]):
        if x1a - x0a < 1.0e-5:
            continue
        mid = (x1a + x0a) / 2
        z0 = max(tr[(tr[:, :, 0].min(1) < mid) & (tr[:, :, 0].max(1) > mid)][:, :, 2].flatten())
        b0, b1 = under(x0a), under(x1a)
        assert z0 > max(b0, b1)
        print("riser", x0a, x1a, z0)
        quad([(x0a, y0, z0), (x1a, y0, z0), (x1a, y1, z0), (x0a, y1, z0)])
        quad(
            [
                (x0a, y0, z0),
                (x0a, y1, z0),
                (x0a, y1, prev if prev is not None else b0),
                (x0a, y0, prev if prev is not None else b0),
            ]
        )
        quad([(x0a, y0, b0), (x1a, y0, b1), (x1a, y0, z0), (x0a, y0, z0)])
        quad([(x0a, y1, z0), (x1a, y1, z0), (x1a, y1, b1), (x0a, y1, b0)])
        prev = z0
    quad([(x1, y0, b1), (x1, y1, b1), (x1, y1, z0), (x1, y0, z0)])
    v = np.array(V)
    f = np.array(F)
ground = mat("Limestone", c.get("top", [0.40, 0.45, 0.49]))
wall = mat("Recess", c.get("wall", [0.18, 0.245, 0.302]))
base = mat("Base", [0.043, 0.068, 0.101])
me = mesh("terrain", v, f)
o = ob("tile", me, ground)
me.materials.append(wall)
me.materials.append(base)
for poly in me.polygons:
    if abs(poly.normal.z) < 0.72:
        poly.material_index = 1
    elif poly.center.z < -0.55 and "stair" not in name:
        poly.material_index = 2
if c.get("bevel", False):
    mod = o.modifiers.new("Edge catchlight", "BEVEL")
    mod.width = 0.0045
    mod.segments = 2
    mod.limit_method = "ANGLE"
    mod.angle_limit = 0.66
    mod.use_clamp_overlap = False
    mod.harden_normals = True
pieces = []
raw = np.load(Path("challenge") / "robot.npz")
for j, (p, link, _, _) in enumerate(json.load(open(Path("challenge") / "robot.json"))):
    if "/visuals/" not in p:
        continue
    vv = raw["v%d" % j]
    ff = raw["i%d" % j].reshape(-1, 3)
    vs, idx = np.unique(vv.round(6), axis=0, return_inverse=True)
    fs = idx[ff]
    mm = mesh(p, vs, fs)
    mm.polygons.foreach_set("use_smooth", np.ones(len(mm.polygons), dtype=bool))
    pieces.append((B.index(link), mm, j))
for order, i in enumerate(steps):
    active = i == ref
    alpha = c.get("fades", [0.44 + 0.48 * j / max(1, len(steps) - 1) for j in range(len(steps))])[order]
    if active:
        alpha = 1
    coat = mat(
        "Shell",
        c.get("coat", [0.006, 0.285, 0.265]) if active else [0.043, 0.085, 0.137],
        0.32,
        0.31,
        alpha,
    )
    dark = mat("Carbon", [0.008, 0.015, 0.025] if active else [0.015, 0.029, 0.049], 0.18, 0.27, alpha)
    bright = mat("Sole", [0.009, 0.027, 0.042], 0.1, 0.4, alpha)
    for b, part, j in pieces:
        ma = (
            dark
            if j in (0, 2, 8, 14, 15, 17, 18, 19, 27, 23, 24, 25, 26, 31, 32, 33, 34)
            else bright
            if j in (7, 13)
            else coat
        )
        link = ob(B[b], part, ma)
        q = pose[i, b]
        link.matrix_world = (
            Matrix.Translation(Vector(q[:3])) @ Quaternion(q[3:]).normalized().to_matrix().to_4x4()
        )
# Sample coordinates match the yaw-aligned scanner. Height comes directly from the online decoder.
pred = a["pred"][ref, c.get("packed", e), 0]
assert pred.shape == (21, 23) and np.isfinite(pred).all()
q = pose[ref, 9, 3:]
w, x, y, z = q
theta = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def at(i, j):
    dx = (j - 6) * 0.05
    dy = (i - 10) * 0.05
    return pose[ref, 9, :3] + np.array(
        [
            math.cos(theta) * dx - math.sin(theta) * dy,
            math.sin(theta) * dx + math.cos(theta) * dy,
            pred[i, j],
        ]
    )


grid = np.array([at(i, j) for i, j in np.ndindex(21, 23)])
# Select grid centres by XY containment in the original stone-top triangles.
# Neither predicted support nor reconstructed Z influences the display mask.
keep = np.ones(pred.shape, dtype=bool)
if "tread_plane_z" in c:
    terrain = np.load(folder / "floor.npz")
    tri = (terrain["v0"].astype(float) - origin)[terrain["i0"].reshape(-1, 3)]
    tri = tri[np.all(np.abs(tri[:, :, 2] - c["tread_plane_z"]) < 1.0e-5, axis=1), :, :2]
    xy = grid[:, :2]
    nearby = ((tri.max(1) >= xy.min(0)) & (tri.min(1) <= xy.max(0))).all(1)
    covered = np.zeros(len(xy), dtype=bool)
    for triangle in tri[nearby]:
        edges = np.roll(triangle, -1, axis=0) - triangle
        if abs(np.linalg.det(edges[:2])) < 1.0e-12:
            continue
        dxy = xy[:, None, :] - triangle
        side = edges[:, 0] * dxy[:, :, 1] - edges[:, 1] * dxy[:, :, 0]
        covered |= (side >= -1.0e-10).all(1) | (side <= 1.0e-10).all(1)
    keep = covered.reshape(pred.shape)
    assert keep.any()
np.savez(
    name + "_grid.npz",
    height_m=pred,
    display_candidates=keep,
    xyz_m=grid.reshape(21, 23, 3),
    origin_w=origin,
    torso=pose[ref, 9],
    t=ref * 0.04,
)
grid = grid[keep.ravel()]
if c.get("show", True):
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=c.get("rad", 0.013))
    template = bpy.context.object
    verts = np.array([v.co[:] for v in template.data.vertices])
    faces = np.array([p.vertices[:] for p in template.data.polygons])
    bpy.data.objects.remove(template, do_unlink=True)
    V = (grid[:, None] + verts[None]).reshape(-1, 3)
    F = (faces[None] + np.arange(len(grid))[:, None, None] * len(verts)).reshape(-1, 3)
    mm = mesh("Predicted elevation", V, F)
    dot = mat("Predicted elevation", c.get("dots", [0.96, 0.136, 0.006]), 0.05, 0.5)
    sh = dot.node_tree.nodes.get("Principled BSDF")
    sh.inputs["Emission Color"].default_value = (*c.get("dots", [0.96, 0.136, 0.006]), 1)
    sh.inputs["Emission Strength"].default_value = 0.33
    cloud = ob("StepJEPA | 5 cm", mm, dot)
    cloud.visible_shadow = False


def light(loc, power, size, rgb):
    bpy.ops.object.light_add(type="AREA", location=loc)
    l = bpy.context.object
    l.rotation_euler = (Vector(c["aim"]) - l.location).to_track_quat("-Z", "Y").to_euler()
    l.data.shape = "DISK"
    l.data.size = size
    l.data.energy = power
    l.data.color = rgb


light((-3, -4, 7), 490, 3.0, (1, 0.94, 0.84))
light((2, 3, 5), 310, 3, (0.84, 0.926, 1))
light((5, -2, 2.7), 100, 2.5, (0.8, 0.9, 1))
az, el = np.radians(c["angles"])
eye = Vector([np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)])
bpy.ops.object.camera_add(location=Vector(c["aim"]) + eye * 22)
cam = bpy.context.object
cam.rotation_euler = (-eye).to_track_quat("-Z", "Y").to_euler()
cam.data.type = "ORTHO"
cam.data.ortho_scale = c["scale"]
s.camera = cam
bpy.context.view_layer.update()
if c.get("overlay") and c.get("show", True):
    # Project terrain-occluded predictions in the same orthographic view. Never move labels horizontally or vertically in image space.
    cloud.hide_render = True
    cloud.hide_set(True)
    from mathutils.bvhtree import BVHTree

    bvh = BVHTree.FromPolygons([Vector(pt) for pt in v], f.tolist(), all_triangles=True)
    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    pts = [[], []]
    for point in grid:
        p3 = Vector(point)
        eyeDist = 4
        hit, pt, nrm, i, obj, trans = s.ray_cast(
            deps, p3 + eyeDist * eye, -eye, distance=eyeDist - 0.003
        )
        if hit and obj.name not in ["tile", "StepJEPA | 5 cm"]:
            continue
        inside = bvh.ray_cast(p3 + eyeDist * eye, -eye, eyeDist - 0.003)[0] is not None
        pts[int(inside)].append(np.array(p3 + eye * eyeDist))
    for idx, Q in enumerate(pts):
        if not len(Q):
            continue
        rmult = [1, 0.87][idx]
        cloudv = (np.array(Q)[:, None] + verts[None] * rmult).reshape(-1, 3)
        cloudf = (faces[None] + np.arange(len(Q))[:, None, None] * len(verts)).reshape(-1, 3)
        mm = mesh("Projected points", cloudv, cloudf)
        basecol = c.get("dots", [0.87, 0.098, 0.005]) if idx == 0 else [0.73, 0.047, 0.003]
        dots = mat("Depth cue", basecol, 0, 0.75, [1, 0.9][idx])
        sh = dots.node_tree.nodes.get("Principled BSDF")
        sh.inputs["Emission Color"].default_value = (*basecol, 1)
        sh.inputs["Emission Strength"].default_value = 0.3
        cobj = ob("Projection", mm, dots)
        cobj.visible_shadow = False
        cobj.visible_diffuse = False
        cobj.visible_glossy = False
    print("markers", len(pts[0]), len(pts[1]))
if c.get("fit"):
    uv = np.array(
        [
            world_to_camera_view(s, cam, Vector(pt))[:2]
            for pt in np.vstack(
                (v, pose[steps, 9, :3] + [0, 0, 0.52], pose[steps, 9, :3] + [0.26, 0, 0.42])
            )
        ]
    )
    dx, dy = (uv.max(0) + uv.min(0)) * 0.5 - 0.5
    matcam = cam.matrix_world.to_3x3()
    cam.location += matcam @ Vector(
        (dx * cam.data.ortho_scale, dy * cam.data.ortho_scale / c["aspect"], 0)
    )
    cam.data.ortho_scale *= max(np.ptp(uv, axis=0)) * 1.045
    bpy.context.view_layer.update()


def proj(x):
    v = world_to_camera_view(s, cam, Vector(x))
    return [v.x, 1 - v.y]


p = pose[ref, 9]
yaw = Quaternion(p[3:]).to_euler().z


def loc(x, y, z):
    return p[:3] + np.array([x * np.cos(yaw) - y * np.sin(yaw), y * np.cos(yaw) + x * np.sin(yaw), z])


meta = dict(
    name=name,
    env=e,
    frames=[2 * i for i in steps],
    time=[round(i * 0.04, 2) for i in steps],
    ref=2 * ref,
    t=round(ref * 0.04, 2),
    arrival=round((last + 1) * dt, 3),
    torso=proj(p[:3]),
    feet=[proj(pose[ref, k, :3]) for k in (18, 19)],
    outline=[
        proj(loc(x, y, z))
        for x, y, z in [(-0.3, -0.5, -0.79), (0.8, -0.5, -0.79), (0.8, 0.5, -0.79), (-0.3, 0.5, -0.79)]
    ],
)
if "tread_plane_z" in c:
    meta.update(
        selection="stone_top_triangle_xy",
        tread_plane_z=c["tread_plane_z"],
        candidate_count=int(keep.sum()),
        visible_count=sum(map(len, pts)),
    )
json.dump(meta, open(name + ".json", "w"), indent=2)
s.render.filepath = str(D / (name + ".png"))
bpy.ops.render.render(write_still=True)
