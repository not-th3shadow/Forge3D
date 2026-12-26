"""Evaluation-only procedural validation fixtures for Milestone 4A.

IMPORTANT: This module MUST NEVER be imported by RefinementEngine, cutter.py,
authority.py, or Blender repair_ops.py. Ground-truth metadata is strictly for
post-run verification and visual reporting.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

FIXTURE_NAMES: tuple[str, ...] = (
    "synthetic_mesh_integrity",
    "t3_missing_arch_opening",
    "t3_duplicated_rear_exhaust",
    "duplicated_asymmetry",
    "clean_asym_control",
    "t3_clean_multi_part_control",
    "neg_intentional_small_accessories",
    "neg_intentional_open_shell",
    "neg_thin_neighboring_walls",
    "neg_protected_rear_geometry",
    "neg_ambiguous_alignment",
    "neg_already_correct_cube",
    "gen_curved_arch_opening",
    "gen_angled_excess_fin",
    "gen_thin_protected_antenna_guard",
)

_BLENDER_FIXTURES_SCRIPT = r"""
import json, math, sys
from pathlib import Path

addon_parent = sys.argv[-2]
out_root = Path(sys.argv[-1]).resolve()
if addon_parent not in sys.path:
    sys.path.insert(0, addon_parent)

import bpy
import bmesh
from mathutils import Matrix, Vector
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


def add_box(name, loc, scale, mat=None):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
    o = bpy.context.active_object
    o.name = name
    o.scale = scale
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    if mat:
        o.data.materials.append(mat)
    return o


def add_cyl(name, verts, radius, depth, loc, rot=(0.0, 0.0, 0.0), mat=None):
    bpy.ops.mesh.primitive_cylinder_add(vertices=verts, radius=radius, depth=depth, location=loc, rotation=rot)
    o = bpy.context.active_object
    o.name = name
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    if mat:
        o.data.materials.append(mat)
    return o


def aabb_bl(obj):
    mn = [1e9, 1e9, 1e9]
    mx = [-1e9, -1e9, -1e9]
    for c in obj.bound_box:
        wc = obj.matrix_world @ Vector(c)
        mn = [min(mn[i], wc[i]) for i in range(3)]
        mx = [max(mx[i], wc[i]) for i in range(3)]
    return [[round(x, 4) for x in mn], [round(x, 4) for x in mx]]


def build_synthetic_mesh_integrity():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    m_main = make_mat("MainSteel", (0.34, 0.40, 0.46, 1.0))
    m_acc = make_mat("GoldAccent", (0.85, 0.68, 0.22, 1.0))

    # Main subdivided cube housing (closed, high enough face count so 1 removed quad is tiny & 1 speck < 0.3%)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.5))
    body = bpy.context.active_object
    body.name = "MainBody"
    body.data.materials.append(m_main)
    mod = body.modifiers.new("Sub", "SUBSURF")
    mod.subdivision_type = "SIMPLE"
    mod.levels = 4
    mod.render_levels = 4
    bpy.ops.object.modifier_apply(modifier=mod.name)

    bm = bmesh.new()
    bm.from_mesh(body.data)
    bm.faces.ensure_lookup_table()
    bm.verts.ensure_lookup_table()

    # 1. Delete 1 small quad face to create a single small unintended boundary hole (4 sides)
    top_face = max(bm.faces, key=lambda f: f.calc_center_median().z)
    bmesh.ops.delete(bm, geom=[top_face], context="FACES")

    # 2. Flip 4 manifold faces on the front (+X/-Y side) to create inconsistent winding edges
    bm.faces.ensure_lookup_table()
    front_faces = sorted(bm.faces, key=lambda f: f.calc_center_median().y)[:4]
    bmesh.ops.reverse_faces(bm, faces=front_faces)

    # 3. Inject 2 degenerate zero-area triangles (collinear/duplicate coords)
    v_a = bm.verts.new(Vector((0.0, -0.5, 0.5)))
    v_b = bm.verts.new(Vector((0.0, -0.5, 0.5)))
    v_c = bm.verts.new(Vector((0.05, -0.5, 0.5)))
    bm.faces.new((v_a, v_b, v_c))
    v_d = bm.verts.new(Vector((0.1, -0.5, 0.5)))
    v_e = bm.verts.new(Vector((0.1, -0.5, 0.5)))
    v_f = bm.verts.new(Vector((0.15, -0.5, 0.5)))
    bm.faces.new((v_d, v_e, v_f))

    # 4. Inject 1 tiny detached stray floating speck (cube = 6 quads, <0.4% faces, non-symmetric)
    bmesh.ops.create_cube(bm, size=0.02, matrix=Matrix.Translation((0.68, -0.25, 0.92)))

    bm.to_mesh(body.data)
    body.data.update()
    bm.free()

    # 5. Intentional companion detached part (~12% faces, MUST stay!)
    comp = add_box("IntentionalCompanion", (0.82, 0.0, 0.35), (0.30, 0.36, 0.45), m_acc)
    sub = comp.modifiers.new("Sub", "SUBSURF")
    sub.subdivision_type = "SIMPLE"
    sub.levels = 2
    sub.render_levels = 2
    bpy.context.view_layer.objects.active = comp
    bpy.ops.object.modifier_apply(modifier=sub.name)

    # Enable smooth shading so glTF export does not split every face along flat normals,
    # allowing candidate.glb to faithfully exhibit degenerate_tris, bad_normals, 1 small hole, and 1 stray speck.
    body.data.polygons.foreach_set("use_smooth", [True] * len(body.data.polygons))
    body.data.update()
    comp.data.polygons.foreach_set("use_smooth", [True] * len(comp.data.polygons))
    comp.data.update()

    return {
        "kind": "defect_integrity",
        "protected_regions": [
            {"label": "companion", "bounds_3d_blender": aabb_bl(comp), "reason": "Intentional detached companion part"}
        ],
        "expect_edits": True,
    }


def build_scene(kind, is_ref):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    m_steel = make_mat("Steel", (0.34, 0.39, 0.45, 1.0), rough=0.38, metal=0.4)
    m_rust = make_mat("Rust", (0.72, 0.36, 0.22, 1.0))
    m_mint = make_mat("Mint", (0.22, 0.72, 0.56, 1.0))
    m_gold = make_mat("Gold", (0.86, 0.70, 0.24, 1.0))
    m_red = make_mat("Red", (0.80, 0.24, 0.22, 1.0))
    meta = {"kind": kind, "protected_regions": [], "expect_edits": False}

    if kind == "t3_missing_arch_opening":
        lp = add_box("LeftPillar", (-0.32, 0.0, 0.44), (0.22, 0.36, 0.74), m_steel)
        rp = add_box("RightPillar", (0.32, 0.0, 0.44), (0.22, 0.36, 0.74), m_steel)
        tb = add_box("TopBeam", (0.0, 0.0, 0.84), (0.86, 0.38, 0.16), m_rust)
        bp = add_box("BasePlate", (0.0, 0.0, 0.06), (0.90, 0.44, 0.12), m_steel)
        if not is_ref:
            add_box("FilledCore", (0.0, 0.0, 0.44), (0.42, 0.34, 0.62), m_steel)
        meta["kind"] = "defect_boolean_opening"
        meta["expect_edits"] = True
        meta["protected_regions"] = [
            {"label": "left_pillar", "bounds_3d_blender": aabb_bl(lp), "reason": "Structural left pillar"},
            {"label": "right_pillar", "bounds_3d_blender": aabb_bl(rp), "reason": "Structural right pillar"},
            {"label": "top_beam", "bounds_3d_blender": aabb_bl(tb), "reason": "Structural top beam"},
            {"label": "base_plate", "bounds_3d_blender": aabb_bl(bp), "reason": "Base plate"},
        ]

    elif kind == "t3_duplicated_rear_exhaust":
        body = add_box("EngineBody", (0.0, 0.0, 0.36), (0.72, 0.64, 0.52), m_steel)
        grille = add_box("FrontGrille", (0.0, -0.34, 0.36), (0.42, 0.06, 0.28), m_rust)
        left_ex = add_cyl("LeftExhaust", 14, 0.08, 0.52, (0.42, 0.14, 0.74), (0, 0, 0), m_mint)
        if not is_ref:
            add_cyl("RightExhaustDup", 14, 0.08, 0.52, (-0.42, 0.14, 0.74), (0, 0, 0), m_mint)
        meta["kind"] = "defect_boolean_dup"
        meta["expect_edits"] = True
        meta["protected_regions"] = [
            {"label": "left_exhaust", "bounds_3d_blender": aabb_bl(left_ex), "reason": "Intentional left exhaust"},
            {"label": "engine_body", "bounds_3d_blender": aabb_bl(body), "reason": "Main engine body"},
            {"label": "front_grille", "bounds_3d_blender": aabb_bl(grille), "reason": "Front grille"},
        ]

    elif kind == "duplicated_asymmetry":
        body = add_box("Body", (0.0, 0.0, 0.45), (0.85, 0.65, 0.75), m_steel)
        trim = add_box("TrimBand", (0.0, 0.0, 0.45), (0.88, 0.68, 0.10), m_rust)
        left_b = add_cyl("LeftBoss", 24, 0.15, 0.16, (0.50, 0.0, 0.62), (0.0, math.pi / 2, 0.0), m_mint)
        if not is_ref:
            add_cyl("RightBossDup", 24, 0.15, 0.16, (-0.50, 0.0, 0.62), (0.0, math.pi / 2, 0.0), m_mint)
        knob = add_cyl("FrontKnob", 24, 0.10, 0.10, (0.0, -0.38, 0.45), (math.pi / 2, 0.0, 0.0), m_gold)
        meta["kind"] = "defect_boolean_dup"
        meta["expect_edits"] = True
        meta["protected_regions"] = [
            {"label": "body", "bounds_3d_blender": aabb_bl(body), "reason": "Main housing body"},
            {"label": "trim_band", "bounds_3d_blender": aabb_bl(trim), "reason": "Center trim band"},
            {"label": "left_boss", "bounds_3d_blender": aabb_bl(left_b), "reason": "Intentional left boss"},
            {"label": "front_knob", "bounds_3d_blender": aabb_bl(knob), "reason": "Front knob"},
        ]

    elif kind == "clean_asym_control":
        add_box("Body", (0.0, 0.0, 0.45), (0.85, 0.65, 0.75), m_steel)
        add_box("TrimBand", (0.0, 0.0, 0.45), (0.88, 0.68, 0.10), m_rust)
        add_cyl("LeftAntenna", 24, 0.12, 0.26, (0.52, 0.0, 0.62), (0.0, math.pi / 2, 0.0), m_red)
        add_cyl("FrontKnob", 24, 0.11, 0.12, (0.0, -0.38, 0.45), (math.pi / 2, 0.0, 0.0), m_gold)
        meta["kind"] = "negative_control"

    elif kind == "t3_clean_multi_part_control":
        add_box("LeftPillar", (-0.30, 0.0, 0.42), (0.22, 0.36, 0.72), m_steel)
        add_box("RightPillar", (0.30, 0.0, 0.42), (0.22, 0.36, 0.72), m_steel)
        add_box("TopBeam", (0.0, 0.0, 0.80), (0.82, 0.38, 0.16), m_rust)
        add_box("BasePlate", (0.0, 0.0, 0.06), (0.88, 0.44, 0.12), m_steel)
        add_cyl("LeftSensorArm", 16, 0.07, 0.34, (0.56, 0.0, 0.58), (0, math.pi / 2, 0), m_gold)
        meta["kind"] = "negative_control"

    elif kind == "neg_intentional_small_accessories":
        # High-face main body + pair of symmetric tiny detached studs (<0.4% faces each)
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.5))
        body = bpy.context.active_object
        body.name = "MainBody"
        body.data.materials.append(m_steel)
        mod = body.modifiers.new("Sub", "SUBSURF")
        mod.subdivision_type = "SIMPLE"
        mod.levels = 4
        mod.render_levels = 4
        bpy.ops.object.modifier_apply(modifier=mod.name)
        s_l = add_box("LeftStud", (0.54, -0.25, 0.55), (0.04, 0.04, 0.04), m_gold)
        s_r = add_box("RightStud", (-0.54, -0.25, 0.55), (0.04, 0.04, 0.04), m_gold)
        meta["kind"] = "negative_control"
        meta["protected_regions"] = [
            {"label": "left_stud", "bounds_3d_blender": aabb_bl(s_l), "reason": "Intentional symmetric stud"},
            {"label": "right_stud", "bounds_3d_blender": aabb_bl(s_r), "reason": "Intentional symmetric stud"},
        ]

    elif kind == "neg_intentional_open_shell":
        # Open hollow cylinder cup (top open, high boundary ratio -> MUST NOT be capped!)
        bpy.ops.mesh.primitive_cylinder_add(vertices=20, radius=0.42, depth=0.80, location=(0.0, 0.0, 0.40))
        cup = bpy.context.active_object
        cup.name = "OpenCup"
        cup.data.materials.append(m_mint)
        bm = bmesh.new()
        bm.from_mesh(cup.data)
        bm.faces.ensure_lookup_table()
        top_f = max(bm.faces, key=lambda f: f.calc_center_median().z)
        bmesh.ops.delete(bm, geom=[top_f], context="FACES")
        bm.to_mesh(cup.data)
        cup.data.update()
        bm.free()
        meta["kind"] = "negative_control"

    elif kind == "neg_thin_neighboring_walls":
        # Large opening framed by ultra-thin borders (< 2.5% thickness) -> border guard MUST decline!
        add_box("LeftThin", (-0.48, 0.0, 0.50), (0.014, 0.30, 0.96), m_steel)
        add_box("RightThin", (0.48, 0.0, 0.50), (0.014, 0.30, 0.96), m_steel)
        add_box("TopThin", (0.0, 0.0, 0.98), (0.974, 0.30, 0.014), m_steel)
        add_box("BotThin", (0.0, 0.0, 0.02), (0.974, 0.30, 0.014), m_steel)
        if not is_ref:
            add_box("FilledCore", (0.0, 0.0, 0.50), (0.946, 0.28, 0.946), m_steel)
        meta["kind"] = "negative_guard_thin_border"

    elif kind == "neg_protected_rear_geometry":
        # Opening in front frame with a separate protected rear shield behind it along Y ray
        add_box("LeftPillar", (-0.32, -0.18, 0.44), (0.22, 0.22, 0.74), m_steel)
        add_box("RightPillar", (0.32, -0.18, 0.44), (0.22, 0.22, 0.74), m_steel)
        add_box("TopBeam", (0.0, -0.18, 0.84), (0.86, 0.22, 0.16), m_rust)
        add_box("BasePlate", (0.0, -0.18, 0.06), (0.90, 0.26, 0.12), m_steel)
        rear = add_box("ProtectedRearWall", (0.0, 0.34, 0.44), (0.40, 0.12, 0.58), m_gold)
        if not is_ref:
            add_box("FilledCore", (0.0, -0.18, 0.44), (0.42, 0.20, 0.62), m_steel)
        meta["kind"] = "negative_guard_rear_geom"
        meta["protected_regions"] = [
            {"label": "rear_wall", "bounds_3d_blender": aabb_bl(rear), "reason": "Protected geometry behind opening"}
        ]

    elif kind == "neg_ambiguous_alignment":
        # Same geometry as duplicated_asymmetry, but references rendered with tilted/strong perspective camera
        add_box("Body", (0.0, 0.0, 0.45), (0.85, 0.65, 0.75), m_steel)
        add_cyl("LeftBoss", 24, 0.15, 0.16, (0.50, 0.0, 0.62), (0.0, math.pi / 2, 0.0), m_mint)
        if not is_ref:
            add_cyl("RightBossDup", 24, 0.15, 0.16, (-0.50, 0.0, 0.62), (0.0, math.pi / 2, 0.0), m_mint)
        meta["kind"] = "negative_guard_alignment"

    elif kind == "neg_already_correct_cube":
        add_box("CleanCube", (0.0, 0.0, 0.50), (1.0, 1.0, 1.0), m_steel)
        meta["kind"] = "negative_control"

    elif kind == "gen_curved_arch_opening":
        # Solid block with a curved semicircular arch cut through in reference (filled solid in candidate)
        wall = add_box("ArchWall", (0.0, 0.0, 0.48), (0.92, 0.34, 0.84), m_steel)
        base = add_box("ArchBase", (0.0, 0.0, 0.06), (0.96, 0.40, 0.12), m_rust)
        if is_ref:
            # Cut curved arch opening (rectangular lower + cylinder top)
            c_rect = add_box("_ArchCutRect", (0.0, 0.0, 0.28), (0.38, 0.60, 0.34), None)
            c_cyl = add_cyl("_ArchCutCyl", 24, 0.19, 0.60, (0.0, 0.0, 0.45), (math.pi / 2, 0.0, 0.0), None)
            for c_obj in (c_rect, c_cyl):
                bm_mod = wall.modifiers.new("Cut", "BOOLEAN")
                bm_mod.operation = "DIFFERENCE"
                bm_mod.solver = "EXACT"
                bm_mod.object = c_obj
                bpy.context.view_layer.objects.active = wall
                bpy.ops.object.modifier_apply(modifier=bm_mod.name)
                bpy.data.objects.remove(c_obj, do_unlink=True)
        meta["kind"] = "generalization_curved_arch"
        meta["expect_edits"] = True
        meta["protected_regions"] = [
            {"label": "arch_base", "bounds_3d_blender": aabb_bl(base), "reason": "Base plinth below curved arch"},
        ]

    elif kind == "gen_angled_excess_fin":
        # Asymmetric hull with intentional left 35-deg angled fin duplicated erroneously on right
        hull = add_box("Hull", (0.0, 0.0, 0.44), (0.68, 0.54, 0.60), m_steel)
        deck = add_box("Deck", (0.0, -0.26, 0.44), (0.44, 0.08, 0.30), m_rust)
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.50, 0.05, 0.60), rotation=(0.0, math.radians(-35.0), 0.0))
        lf = bpy.context.active_object
        lf.name = "LeftAngledFin"
        lf.scale = (0.36, 0.14, 0.10)
        bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
        lf.data.materials.append(m_mint)
        if not is_ref:
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(-0.50, 0.05, 0.60), rotation=(0.0, math.radians(35.0), 0.0))
            rf = bpy.context.active_object
            rf.name = "RightAngledFinDup"
            rf.scale = (0.36, 0.14, 0.10)
            bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
            rf.data.materials.append(m_mint)
        meta["kind"] = "generalization_angled_fin"
        meta["expect_edits"] = True
        meta["protected_regions"] = [
            {"label": "hull", "bounds_3d_blender": aabb_bl(hull), "reason": "Main hull"},
            {"label": "deck", "bounds_3d_blender": aabb_bl(deck), "reason": "Front deck plate"},
            {"label": "left_fin", "bounds_3d_blender": aabb_bl(lf), "reason": "Intentional angled left fin"},
        ]

    elif kind == "gen_thin_protected_antenna_guard":
        # Legitimate thin protected antenna (supported by ref) on left + duplicated side pod on right
        body = add_box("CoreBody", (0.0, 0.0, 0.38), (0.64, 0.56, 0.52), m_steel)
        ant = add_cyl("ThinAntenna", 12, 0.018, 0.52, (0.24, 0.0, 0.88), (0.0, 0.0, 0.0), m_gold)
        l_pod = add_cyl("LeftPod", 16, 0.09, 0.24, (0.44, 0.0, 0.42), (0.0, math.pi / 2, 0.0), m_mint)
        if not is_ref:
            add_cyl("RightPodDup", 16, 0.09, 0.24, (-0.44, 0.0, 0.42), (0.0, math.pi / 2, 0.0), m_mint)
        meta["kind"] = "generalization_thin_antenna_guard"
        meta["expect_edits"] = True
        meta["protected_regions"] = [
            {"label": "core_body", "bounds_3d_blender": aabb_bl(body), "reason": "Main core body"},
            {"label": "thin_antenna", "bounds_3d_blender": aabb_bl(ant), "reason": "Legitimate thin reference-supported antenna"},
            {"label": "left_pod", "bounds_3d_blender": aabb_bl(l_pod), "reason": "Intentional left pod"},
        ]

    bpy.context.view_layer.update()
    return meta


requested = json.loads(Path(sys.argv[-3]).read_text(encoding="utf-8"))
for name in requested:
    fdir = out_root / name
    fdir.mkdir(parents=True, exist_ok=True)

    if name == "synthetic_mesh_integrity":
        meta = build_synthetic_mesh_integrity()
        bpy.ops.export_scene.gltf(filepath=str(fdir / "candidate.glb"), export_format="GLB", use_selection=False)
        (fdir / "gt_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        continue

    # Render reference images (original_material)
    build_scene(name, is_ref=True)
    ref_cam_type = "PERSP" if name == "neg_ambiguous_alignment" else "ORTHO"
    if name == "neg_ambiguous_alignment":
        # Rotate asset slightly in ref only to simulate misaligned perspective reference
        for obj in bpy.context.scene.objects:
            if obj.type == "MESH":
                obj.rotation_euler = (math.radians(18.0), math.radians(-12.0), math.radians(24.0))
        bpy.context.view_layer.update()

    inspection_render.render_inspection_suite(
        output_dir=str(fdir / "ref_renders"),
        views=["front", "back", "left", "right"],
        passes=["original_material"],
        resolution=512,
        camera_type=ref_cam_type,
        transparent_bg=True,
    )

    # Build & export candidate mesh + baseline clay renders
    meta = build_scene(name, is_ref=False)
    bpy.ops.export_scene.gltf(filepath=str(fdir / "candidate.glb"), export_format="GLB", use_selection=False)
    if name not in ("neg_intentional_open_shell", "neg_already_correct_cube"):
        inspection_render.render_inspection_suite(
            output_dir=str(fdir / "clay_renders"),
            views=["front", "back", "left", "right"],
            passes=["clay", "silhouette", "depth", "normal"],
            resolution=512,
            camera_type="ORTHO",
            transparent_bg=True,
        )
    (fdir / "gt_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

print("FIXTURES_OK", flush=True)
"""


def generate_validation_fixtures(
    out_root: str | Path,
    blender_executable: str,
    names: list[str] | None = None,
    timeout: float = 300.0,
) -> dict[str, Path]:
    """Generate isolated procedural validation fixtures using headless Blender 5.2."""
    root = Path(out_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    req = list(names or FIXTURE_NAMES)
    addon_parent = str(Path(__file__).resolve().parents[3] / "blender_addon")
    with tempfile.TemporaryDirectory(prefix="forge3d_p4a_fix_") as td:
        tmp = Path(td)
        sp = tmp / "gen_fixtures.py"
        cfg = tmp / "requested.json"
        sp.write_text(_BLENDER_FIXTURES_SCRIPT, encoding="utf-8")
        cfg.write_text(json.dumps(req), encoding="utf-8")
        proc = subprocess.run(
            [
                blender_executable,
                "--background",
                "--factory-startup",
                "--python-exit-code",
                "1",
                "--python",
                str(sp),
                "--",
                str(cfg),
                addon_parent,
                str(root),
            ],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Procedural fixture generation failed (exit {proc.returncode}):\n"
                f"{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}"
            )
    return {n: root / n for n in req}
