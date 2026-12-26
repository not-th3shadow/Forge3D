"""Evaluation-only procedural validation & fresh holdout fixtures for Milestone 4B.

IMPORTANT: NEVER imported by RefinementEngine, silhouette_solver.py, candidates.py,
evaluator.py, authority.py, or Blender deform_ops.py. Ground-truth metadata is strictly
for post-run verification and visual reporting.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

DEV_4B_FIXTURES: tuple[str, ...] = (
    "def_oversized_protrusion",
    "def_undersized_protrusion",
    "def_curved_silhouette",
    "def_outward_bulge",
    "def_inward_dent",
    "def_incorrect_taper",
    "def_distorted_curved_horn",
    "def_distorted_tail",
    "def_thin_protected_neighbor",
    "def_nearby_disconnected_surfaces",
    "def_hard_mechanical_edges",
    "neg_4b_intentional_asymmetry",
    "neg_4b_conflicting_multiview",
    "neg_4b_ambiguous_perspective",
    "neg_4b_already_correct",
)

HOLDOUT_4B_FIXTURES: tuple[str, ...] = (
    "holdout_organic_shoulder_bulge",
    "holdout_curved_blade_taper",
    "holdout_mechanical_flange_dent",
    "holdout_close_fingers_isolation",
)

_BLENDER_4B_SCRIPT = r"""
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


def add_sub_box(name, loc, scale, levels=3, mat=None, smooth=False):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
    o = bpy.context.active_object
    o.name = name
    o.scale = scale
    bpy.ops.object.transform_apply(scale=True)
    if levels > 0:
        mod = o.modifiers.new("Sub", "SUBSURF")
        mod.subdivision_type = "SIMPLE"
        mod.levels = levels
        mod.render_levels = levels
        bpy.ops.object.modifier_apply(modifier=mod.name)
    if smooth:
        o.data.polygons.foreach_set("use_smooth", [True] * len(o.data.polygons))
    if mat:
        o.data.materials.append(mat)
    o.data.update()
    return o


def add_sphere_body(name, loc, scale, seg=28, ring=18, mat=None):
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


def build_curved_tube(name, pts, radii, seg=14, mat=None):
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
    m_steel = make_mat("Steel", (0.34, 0.39, 0.45, 1.0), rough=0.38, metal=0.35)
    m_org = make_mat("Organic", (0.56, 0.44, 0.36, 1.0), rough=0.58)
    m_mint = make_mat("Mint", (0.24, 0.72, 0.56, 1.0), rough=0.40)
    m_gold = make_mat("Gold", (0.86, 0.70, 0.24, 1.0), rough=0.35, metal=0.5)
    m_rust = make_mat("Rust", (0.72, 0.36, 0.22, 1.0), rough=0.50)
    meta = {"kind": kind, "category": "deform_positive", "protected_regions": [], "expect_edits": True}

    if kind == "def_oversized_protrusion":
        body = add_sub_box("Chassis", (0.0, 0.0, 0.45), (0.76, 0.56, 0.66), levels=2, mat=m_steel)
        boss = add_sphere_body("SideBoss", (-0.42, 0.0, 0.48), (0.36 if is_ref else 0.72, 0.42, 0.42), mat=m_mint)
        meta["protected_regions"] = [
            {"label": "chassis_right", "bounds_3d_blender": [[0.0, -0.35, 0.05], [0.45, 0.35, 0.85]], "reason": "Opposite side chassis"}
        ]
        meta["defect_hint"] = "excess_silhouette"

    elif kind == "def_undersized_protrusion":
        add_sub_box("Chassis", (0.0, 0.0, 0.45), (0.76, 0.56, 0.66), levels=2, mat=m_steel)
        add_sphere_body("SideBoss", (-0.42, 0.0, 0.48), (0.68 if is_ref else 0.30, 0.42, 0.42), mat=m_mint)
        meta["protected_regions"] = [
            {"label": "chassis_right", "bounds_3d_blender": [[0.0, -0.35, 0.05], [0.45, 0.35, 0.85]], "reason": "Opposite side chassis"}
        ]
        meta["defect_hint"] = "missing_silhouette"

    elif kind == "def_curved_silhouette":
        vase = add_sphere_body("OrganicHull", (0.0, 0.0, 0.50), (0.85, 0.78, 1.15), seg=32, ring=22, mat=m_org)
        if not is_ref:
            deform_gauss(vase, (-0.34, 0.0, 0.50), (-0.16, 0.0, 0.0), 0.28)
        meta["protected_regions"] = [
            {"label": "right_side", "bounds_3d_blender": [[0.05, -0.45, 0.0], [0.55, 0.45, 1.0]], "reason": "Opposite hull half"}
        ]
        meta["defect_hint"] = "excess_silhouette"

    elif kind == "def_outward_bulge":
        body = add_sphere_body("Torso", (0.0, 0.0, 0.50), (0.86, 0.72, 1.08), seg=32, ring=22, mat=m_org)
        if not is_ref:
            deform_gauss(body, (0.35, 0.0, 0.56), (0.18, 0.0, 0.0), 0.24)
        meta["protected_regions"] = [
            {"label": "left_lower", "bounds_3d_blender": [[-0.50, -0.45, 0.0], [0.0, 0.45, 1.0]], "reason": "Unaffected opposite side"}
        ]
        meta["defect_hint"] = "excess_silhouette"

    elif kind == "def_inward_dent":
        body = add_sphere_body("Torso", (0.0, 0.0, 0.50), (0.86, 0.72, 1.08), seg=32, ring=22, mat=m_org)
        if not is_ref:
            deform_gauss(body, (0.36, 0.0, 0.52), (-0.18, 0.0, 0.0), 0.25)
        meta["protected_regions"] = [
            {"label": "opposite_side", "bounds_3d_blender": [[-0.50, -0.45, 0.0], [0.0, 0.45, 1.0]], "reason": "Unaffected opposite side"}
        ]
        meta["defect_hint"] = "missing_silhouette"

    elif kind == "def_incorrect_taper":
        pts = [(0.0, 0.0, 0.08 + i * 0.12) for i in range(8)]
        r_ref = [0.28, 0.25, 0.22, 0.19, 0.15, 0.12, 0.09, 0.06]
        r_bad = [0.28, 0.25, 0.22, 0.24, 0.25, 0.22, 0.16, 0.08]
        build_curved_tube("TaperFin", pts, r_ref if is_ref else r_bad, seg=20, mat=m_rust)
        meta["protected_regions"] = [
            {"label": "base_ring", "bounds_3d_blender": [[-0.35, -0.35, 0.0], [0.35, 0.35, 0.26]], "reason": "Anchored base"}
        ]
        meta["defect_hint"] = "excess_silhouette"

    elif kind == "def_distorted_curved_horn":
        head = add_sphere_body("Head", (0.0, 0.0, 0.36), (0.72, 0.70, 0.68), seg=24, ring=16, mat=m_org)
        pts = [(0.16 + i * 0.075, 0.0, 0.56 + 0.08 * i - 0.008 * (i ** 2)) for i in range(7)]
        r_ref = [0.085, 0.072, 0.060, 0.048, 0.038, 0.028, 0.018]
        r_bad = [0.085, 0.075, 0.125, 0.135, 0.105, 0.055, 0.022]
        build_curved_tube("CurvedHorn", pts, r_ref if is_ref else r_bad, seg=16, mat=m_gold)
        meta["protected_regions"] = [
            {"label": "head", "bounds_3d_blender": aabb_bl(head), "reason": "Protected head"}
        ]
        meta["defect_hint"] = "excess_silhouette"

    elif kind == "def_distorted_tail":
        leg = add_sub_box("ProtectedLeg", (0.0, 0.0, 0.42), (0.28, 0.32, 0.72), levels=2, mat=m_steel, smooth=True)
        pts_ref = [(0.26 + i * 0.08, 0.0, 0.28 + 0.05 * math.sin(i * 0.7)) for i in range(7)]
        pts_bad = [(0.26 + i * 0.08, 0.0, 0.28 + 0.14 * math.sin(i * 0.7)) for i in range(7)]
        rad = [0.08, 0.072, 0.064, 0.056, 0.048, 0.038, 0.028]
        build_curved_tube("Tail", pts_ref if is_ref else pts_bad, rad, seg=14, mat=m_org)
        meta["protected_regions"] = [
            {"label": "leg", "bounds_3d_blender": aabb_bl(leg), "reason": "Protected neighboring leg"}
        ]
        meta["defect_hint"] = "excess_silhouette"

    elif kind == "def_thin_protected_neighbor":
        body = add_sphere_body("CoreBody", (0.0, 0.0, 0.42), (0.76, 0.68, 0.80), seg=28, ring=20, mat=m_steel)
        if not is_ref:
            deform_gauss(body, (-0.32, 0.0, 0.44), (-0.18, 0.0, 0.0), 0.24)
        bpy.ops.mesh.primitive_cylinder_add(vertices=12, radius=0.018, depth=0.52, location=(0.24, 0.0, 0.90))
        ant = bpy.context.active_object
        ant.name = "ThinAntenna"
        ant.data.materials.append(m_gold)
        meta["protected_regions"] = [
            {"label": "thin_antenna", "bounds_3d_blender": aabb_bl(ant), "reason": "Thin protected antenna"},
            {"label": "right_half", "bounds_3d_blender": [[0.04, -0.45, 0.0], [0.50, 0.45, 1.25]], "reason": "Protected opposite half"},
        ]
        meta["defect_hint"] = "excess_silhouette"

    elif kind == "def_nearby_disconnected_surfaces":
        # Two parallel subdivided cylinders 1.8cm apart: A is oversized, B MUST move exact 0.0!
        cyl_a = build_curved_tube(
            "CylinderA", [( -0.14, 0.0, 0.12 + i * 0.12) for i in range(6)],
            [0.10] * 6 if is_ref else [0.10, 0.14, 0.17, 0.17, 0.13, 0.10],
            seg=18, mat=m_mint,
        )
        cyl_b = build_curved_tube(
            "CylinderB", [(0.14, 0.0, 0.12 + i * 0.12) for i in range(6)],
            [0.10] * 6, seg=18, mat=m_gold,
        )
        meta["protected_regions"] = [
            {"label": "cylinder_b", "bounds_3d_blender": aabb_bl(cyl_b), "reason": "Nearby disconnected surface"}
        ]
        meta["defect_hint"] = "excess_silhouette"

    elif kind == "def_hard_mechanical_edges":
        chassis = add_sub_box("HardChassis", (0.0, 0.0, 0.46), (0.68, 0.56, 0.68), levels=1, mat=m_steel, smooth=False)
        pod = add_sphere_body("SidePod", (-0.42, 0.0, 0.48), (0.34 if is_ref else 0.72, 0.42, 0.44), mat=m_rust)
        meta["protected_regions"] = [
            {"label": "hard_chassis", "bounds_3d_blender": aabb_bl(chassis), "reason": "Intentional crisp 90-deg edges"}
        ]
        meta["defect_hint"] = "excess_silhouette"

    elif kind == "neg_4b_intentional_asymmetry":
        add_sub_box("Body", (0.0, 0.0, 0.45), (0.76, 0.58, 0.68), levels=1, mat=m_steel)
        add_sphere_body("LeftWingPod", (0.46, 0.0, 0.56), (0.48, 0.36, 0.36), mat=m_gold)
        meta["category"] = "negative_control"
        meta["expect_edits"] = False

    elif kind == "neg_4b_conflicting_multiview":
        body = add_sphere_body("ConflictBody", (0.0, 0.0, 0.50), (0.84, 0.72, 1.04), seg=28, ring=20, mat=m_org)
        if not is_ref:
            deform_gauss(body, (0.34, 0.0, 0.52), (0.12, 0.0, 0.0), 0.24)
        meta["category"] = "negative_guard_conflict"
        meta["expect_edits"] = False

    elif kind == "neg_4b_ambiguous_perspective":
        body = add_sphere_body("PerspBody", (0.0, 0.0, 0.50), (0.84, 0.72, 1.04), seg=28, ring=20, mat=m_org)
        if not is_ref:
            deform_gauss(body, (0.34, 0.0, 0.52), (0.16, 0.0, 0.0), 0.24)
        meta["category"] = "negative_guard_perspective"
        meta["expect_edits"] = False

    elif kind == "neg_4b_already_correct":
        add_sphere_body("CleanSphere", (0.0, 0.0, 0.50), (0.86, 0.80, 1.00), seg=28, ring=20, mat=m_steel)
        meta["category"] = "negative_control"
        meta["expect_edits"] = False

    # === FRESH HOLDOUT FIXTURES (GENERATED ONLY AFTER CODE FREEZE!) ===
    elif kind == "holdout_organic_shoulder_bulge":
        body = add_sphere_body("ShoulderTorso", (0.0, 0.0, 0.50), (0.82, 0.68, 1.12), seg=32, ring=22, mat=m_org)
        if not is_ref:
            deform_gauss(body, (-0.32, 0.0, 0.72), (-0.17, 0.0, 0.04), 0.22)
        meta["category"] = "holdout_organic"
        meta["protected_regions"] = [
            {"label": "right_torso", "bounds_3d_blender": [[0.05, -0.45, 0.0], [0.55, 0.45, 1.15]], "reason": "Protected opposite torso"}
        ]
        meta["defect_hint"] = "excess_silhouette"

    elif kind == "holdout_curved_blade_taper":
        pts = [(0.0, 0.0, 0.06 + i * 0.13) for i in range(8)]
        r_ref = [0.22, 0.20, 0.18, 0.15, 0.12, 0.09, 0.065, 0.04]
        r_bad = [0.22, 0.20, 0.18, 0.21, 0.23, 0.19, 0.12, 0.05]
        build_curved_tube("CurvedBlade", pts, r_ref if is_ref else r_bad, seg=20, mat=m_steel)
        meta["category"] = "holdout_hard_surface"
        meta["protected_regions"] = [
            {"label": "hilt_base", "bounds_3d_blender": [[-0.30, -0.30, 0.0], [0.30, 0.30, 0.22]], "reason": "Hilt base"}
        ]
        meta["defect_hint"] = "excess_silhouette"

    elif kind == "holdout_mechanical_flange_dent":
        body = add_sphere_body("FlangeCore", (0.0, 0.0, 0.48), (0.88, 0.70, 0.96), seg=32, ring=22, mat=m_steel)
        if not is_ref:
            deform_gauss(body, (-0.36, 0.0, 0.48), (0.16, 0.0, 0.0), 0.24)
        meta["category"] = "holdout_hard_surface"
        meta["protected_regions"] = [
            {"label": "right_side", "bounds_3d_blender": [[0.08, -0.45, 0.0], [0.55, 0.45, 1.0]], "reason": "Protected opposite half"}
        ]
        meta["defect_hint"] = "missing_silhouette"

    elif kind == "holdout_close_fingers_isolation":
        fa = build_curved_tube(
            "ThumbPart", [(-0.15, 0.0, 0.10 + i * 0.12) for i in range(6)],
            [0.095] * 6 if is_ref else [0.095, 0.135, 0.165, 0.165, 0.130, 0.095],
            seg=18, mat=m_org,
        )
        fb = build_curved_tube(
            "IndexPart", [(0.15, 0.0, 0.10 + i * 0.12) for i in range(6)],
            [0.095] * 6, seg=18, mat=m_gold,
        )
        meta["category"] = "holdout_isolation"
        meta["protected_regions"] = [
            {"label": "index_part", "bounds_3d_blender": aabb_bl(fb), "reason": "Adjacent disconnected surface"}
        ]
        meta["defect_hint"] = "excess_silhouette"

    bpy.context.view_layer.update()
    return meta


requested = json.loads(Path(sys.argv[-3]).read_text(encoding="utf-8"))
for name in requested:
    fdir = out_root / name
    fdir.mkdir(parents=True, exist_ok=True)

    # Render references
    build_scene(name, is_ref=True)
    ref_cam_type = "PERSP" if name == "neg_4b_ambiguous_perspective" else "ORTHO"
    if name == "neg_4b_ambiguous_perspective":
        for o in bpy.context.scene.objects:
            if o.type == "MESH":
                o.rotation_euler = (math.radians(16.0), math.radians(-10.0), math.radians(22.0))
        bpy.context.view_layer.update()

    if name == "neg_4b_conflicting_multiview":
        # Render front from widened ref, back from narrowed ref -> direct opposing conflict!
        b_obj = bpy.data.objects.get("ConflictBody")
        deform_gauss(b_obj, (0.34, 0.0, 0.52), (0.20, 0.0, 0.0), 0.24)
        inspection_render.render_inspection_suite(
            output_dir=str(fdir / "ref_renders"), views=["front"], passes=["original_material"], resolution=512, camera_type="ORTHO", transparent_bg=True
        )
        build_scene(name, is_ref=True)
        b_obj2 = bpy.data.objects.get("ConflictBody")
        deform_gauss(b_obj2, (0.34, 0.0, 0.52), (-0.18, 0.0, 0.0), 0.24)
        inspection_render.render_inspection_suite(
            output_dir=str(fdir / "ref_renders_back_tmp"), views=["back", "left", "right"], passes=["original_material"], resolution=512, camera_type="ORTHO", transparent_bg=True
        )
        import shutil
        for vw in ("back", "left", "right"):
            src_f = fdir / "ref_renders_back_tmp" / f"{vw}_original_material.png"
            if src_f.exists():
                shutil.copy2(src_f, fdir / "ref_renders" / f"{vw}_original_material.png")
    else:
        inspection_render.render_inspection_suite(
            output_dir=str(fdir / "ref_renders"),
            views=["front", "back", "left", "right"],
            passes=["original_material"],
            resolution=512,
            camera_type=ref_cam_type,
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

print("FIXTURES_4B_OK", flush=True)
"""


def generate_4b_fixtures(
    out_root: str | Path,
    blender_executable: str,
    names: list[str] | tuple[str, ...] | None = None,
    timeout: float = 420.0,
) -> dict[str, Path]:
    root = Path(out_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    req = list(names or DEV_4B_FIXTURES)
    addon_parent = str(Path(__file__).resolve().parents[3] / "blender_addon")
    with tempfile.TemporaryDirectory(prefix="forge3d_p4b_fix_") as td:
        tmp = Path(td)
        sp = tmp / "gen_4b.py"
        cfg = tmp / "requested.json"
        sp.write_text(_BLENDER_4B_SCRIPT, encoding="utf-8")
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
                f"Milestone 4B fixture generation failed (exit {proc.returncode}):\n"
                f"{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}"
            )
    return {n: root / n for n in req}
