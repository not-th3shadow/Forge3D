"""Evaluation-only fresh unseen holdout fixtures for Milestone 4C.1.

IMPORTANT: NEVER imported by production refinement code. Generate and run
ONLY AFTER Stage 7 production code freeze!
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

HOLDOUT_4C1_FIXTURES: tuple[str, ...] = (
    "h4c1_dual_asymmetric_bulge_dent",
    "h4c1_beveled_bracket_protrusion",
    "h4c1_s_curved_tail_twist",
    "h4c1_nested_collar_gap_isolation",
)

_BLENDER_4C1_SCRIPT = r"""
import json, math, sys
from pathlib import Path

addon_parent = sys.argv[-2]
out_root = Path(sys.argv[-1]).resolve()
if addon_parent not in sys.path:
    sys.path.insert(0, addon_parent)

import bpy, bmesh
from mathutils import Vector
from forge3d_bridge import inspection_render


def make_mat(name, rgba, rough=0.42, metal=0.0):
    m = bpy.data.materials.new(name)
    nt = getattr(m, "node_tree", None)
    if nt is None:
        m.use_nodes = True
        nt = m.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metal
    return m


def aabb_bl(obj):
    mn = [1e9, 1e9, 1e9]
    mx = [-1e9, -1e9, -1e9]
    for c in obj.bound_box:
        wc = obj.matrix_world @ Vector(c)
        mn = [min(mn[i], wc[i]) for i in range(3)]
        mx = [max(mx[i], wc[i]) for i in range(3)]
    return [[round(x, 4) for x in mn], [round(x, 4) for x in mx]]


def add_sphere(name, loc, scale, seg=32, ring=22, mat=None):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=seg, ring_count=ring, radius=0.42, location=loc)
    o = bpy.context.active_object
    o.name = name
    o.scale = scale
    bpy.ops.object.transform_apply(scale=True)
    o.data.polygons.foreach_set("use_smooth", [True] * len(o.data.polygons))
    if mat:
        o.data.materials.append(mat)
    o.data.update()
    return o


def deform_gauss(obj, center, disp, radius):
    mw = obj.matrix_world
    mw_inv = mw.inverted()
    ctr = Vector(center)
    dv = Vector(disp)
    for v in obj.data.vertices:
        wp = mw @ v.co
        d = (wp - ctr).length
        if d < radius:
            t = d / radius
            w = math.exp(-3.0 * t * t) * (1.0 - t * t)
            v.co = mw_inv @ (wp + dv * w)
    obj.data.update()


def build_curved_tube(name, pts, radii, seg=18, mat=None):
    bm = bmesh.new()
    rings = []
    for i, (pt, rad) in enumerate(zip(pts, radii)):
        p = Vector(pt)
        if i == 0:
            tan = (Vector(pts[1]) - p).normalized()
        elif i == len(pts) - 1:
            tan = (p - Vector(pts[-2])).normalized()
        else:
            tan = (Vector(pts[i + 1]) - Vector(pts[i - 1])).normalized()
        up = Vector((0, 1, 0)) if abs(tan.y) < 0.85 else Vector((0, 0, 1))
        b1 = tan.cross(up).normalized()
        b2 = tan.cross(b1).normalized()
        ring = []
        for s in range(seg):
            ang = 2.0 * math.pi * s / seg
            vpos = p + (b1 * math.cos(ang) + b2 * math.sin(ang)) * rad
            ring.append(bm.verts.new(vpos))
        rings.append(ring)
    for i in range(len(rings) - 1):
        r0, r1 = rings[i], rings[i + 1]
        for s in range(seg):
            ns = (s + 1) % seg
            bm.faces.new((r0[s], r0[ns], r1[ns], r1[s]))
    bm.faces.new(list(reversed(rings[0])))
    bm.faces.new(rings[-1])
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    o.data.polygons.foreach_set("use_smooth", [True] * len(o.data.polygons))
    if mat:
        o.data.materials.append(mat)
    o.data.update()
    return o


def build_scene(kind, is_ref):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    m_org = make_mat("Organic", (0.58, 0.45, 0.36, 1.0), rough=0.55)
    m_steel = make_mat("Steel", (0.35, 0.40, 0.48, 1.0), rough=0.36, metal=0.45)
    m_gold = make_mat("Gold", (0.85, 0.69, 0.23, 1.0), rough=0.32, metal=0.55)
    m_mint = make_mat("Mint", (0.26, 0.72, 0.56, 1.0), rough=0.40)
    meta = {"kind": kind, "category": "holdout_4c1", "protected_regions": [], "expect_edits": True}

    if kind == "h4c1_dual_asymmetric_bulge_dent":
        # Organic pod with spatially separated bulge (upper right) and dent (lower left)
        body = add_sphere("DualPod", (0.0, 0.0, 0.50), (0.82, 0.70, 1.08), mat=m_org)
        if not is_ref:
            deform_gauss(body, (0.34, 0.0, 0.68), (0.16, 0.0, 0.0), 0.20)
            deform_gauss(body, (-0.34, 0.0, 0.32), (0.14, 0.0, 0.0), 0.20)
        meta["protected_regions"] = [
            {"label": "base_anchor", "bounds_3d_blender": [[-0.22, -0.35, 0.0], [0.22, 0.35, 0.16]], "reason": "Protected base cap"}
        ]

    elif kind == "h4c1_beveled_bracket_protrusion":
        # Hard-surface beveled bracket with smooth excess side boss (crisp edges preserved!)
        bpy.ops.mesh.primitive_cube_add(size=0.68, location=(0.0, 0.0, 0.45))
        br = bpy.context.active_object
        br.name = "BeveledBracket"
        br.scale = (1.0, 0.80, 1.0)
        bpy.ops.object.transform_apply(scale=True)
        mod = br.modifiers.new("Bevel", "BEVEL")
        mod.width = 0.04
        mod.segments = 2
        bpy.ops.object.modifier_apply(modifier=mod.name)
        br.data.polygons.foreach_set("use_smooth", [False] * len(br.data.polygons))
        br.data.materials.append(m_steel)
        br.data.update()
        add_sphere("BracketBoss", (0.40, 0.0, 0.46), (0.34 if is_ref else 0.68, 0.38, 0.38), seg=24, ring=16, mat=m_mint)
        meta["protected_regions"] = [
            {"label": "bracket_core", "bounds_3d_blender": [[-0.36, -0.30, 0.08], [0.22, 0.30, 0.82]], "reason": "Hard-surface beveled bracket"}
        ]

    elif kind == "h4c1_s_curved_tail_twist":
        # Double-curved S-bend appendage next to protected torso block
        torso = add_sphere("BodyAnchor", (-0.18, 0.0, 0.44), (0.62, 0.58, 0.86), seg=24, ring=16, mat=m_steel)
        pts_ref = [(0.14 + i * 0.08, 0.0, 0.30 + 0.04 * math.sin(i * 0.9)) for i in range(8)]
        pts_bad = [(0.14 + i * 0.08, 0.0, 0.30 + 0.11 * math.sin(i * 0.9)) for i in range(8)]
        r_s = [0.078, 0.070, 0.062, 0.055, 0.048, 0.040, 0.032, 0.024]
        build_curved_tube("STail", pts_ref if is_ref else pts_bad, r_s, seg=16, mat=m_org)
        meta["protected_regions"] = [
            {"label": "body_anchor", "bounds_3d_blender": aabb_bl(torso), "reason": "Protected torso anchor"}
        ]

    elif kind == "h4c1_nested_collar_gap_isolation":
        # Oversized inner cylinder next to thin concentric protective collar ring (must NOT move collar!)
        build_curved_tube(
            "InnerShaft", [(0.0, 0.0, 0.08 + i * 0.12) for i in range(7)],
            [0.10] * 7 if is_ref else [0.10, 0.11, 0.15, 0.16, 0.14, 0.11, 0.10],
            seg=18, mat=m_mint,
        )
        bpy.ops.mesh.primitive_torus_add(
            major_radius=0.22, minor_radius=0.022,
            major_segments=28, minor_segments=12,
            location=(0.0, 0.0, 0.44),
        )
        collar = bpy.context.active_object
        collar.name = "CollarRing"
        collar.data.polygons.foreach_set("use_smooth", [True] * len(collar.data.polygons))
        collar.data.materials.append(m_gold)
        collar.data.update()
        meta["protected_regions"] = [
            {"label": "collar_ring", "bounds_3d_blender": aabb_bl(collar), "reason": "Thin protected concentric collar ring"}
        ]

    bpy.context.view_layer.update()
    return meta


requested = json.loads(Path(sys.argv[-3]).read_text(encoding="utf-8"))
for name in requested:
    fdir = out_root / name
    fdir.mkdir(parents=True, exist_ok=True)
    build_scene(name, is_ref=True)
    inspection_render.render_inspection_suite(
        output_dir=str(fdir / "ref_renders"),
        views=["front", "back", "left", "right"],
        passes=["original_material"],
        resolution=512,
        camera_type="ORTHO",
        transparent_bg=True,
    )
    meta = build_scene(name, is_ref=False)
    bpy.ops.export_scene.gltf(filepath=str(fdir / "candidate.glb"), export_format="GLB", use_selection=False, export_normals=True)
    inspection_render.render_inspection_suite(
        output_dir=str(fdir / "clay_renders"),
        views=["front", "back", "left", "right"],
        passes=["clay", "silhouette", "depth", "normal"],
        resolution=512,
        camera_type="ORTHO",
        transparent_bg=True,
    )
    (fdir / "gt_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

print("FIXTURES_4C1_OK", flush=True)
"""


def generate_4c1_fixtures(
    out_root: str | Path,
    blender_executable: str,
    names: list[str] | tuple[str, ...] | None = None,
    timeout: float = 360.0,
) -> dict[str, Path]:
    root = Path(out_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    req = list(names or HOLDOUT_4C1_FIXTURES)
    addon_parent = str(Path(__file__).resolve().parents[3] / "blender_addon")
    with tempfile.TemporaryDirectory(prefix="forge3d_p4c1_fix_") as td:
        tmp = Path(td)
        sp = tmp / "gen_4c1.py"
        cfg = tmp / "requested.json"
        sp.write_text(_BLENDER_4C1_SCRIPT, encoding="utf-8")
        cfg.write_text(json.dumps(req), encoding="utf-8")
        proc = subprocess.run(
            [
                blender_executable, "--background", "--factory-startup",
                "--python-exit-code", "1", "--python", str(sp),
                "--", str(cfg), addon_parent, str(root),
            ],
            capture_output=True, text=True, timeout=timeout,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Milestone 4C.1 fixture generation failed (exit {proc.returncode}):\n"
                f"{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}"
            )
    return {nm: root / nm for nm in req}
