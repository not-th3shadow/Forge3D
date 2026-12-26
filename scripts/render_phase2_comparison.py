"""Render identical 5-angle neutral studio clay comparison grid for Phase 2 benchmarks."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

PROJECT_DIR = Path(r"H:\Forge3D\Projects\Phase2_Asymmetric_Benchmark")
RENDERS_DIR = PROJECT_DIR / "renders"
ARTIFACT_COPY = Path(
    r"C:\Users\Dylan\.gemini\antigravity\brain\13926658-f22a-4b2e-a36e-0a201288701d\phase2_clay_comparison_grid.png"
)
import shutil

BLENDER_EXE = Path(shutil.which("blender") or r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe")
TILE_SIZE = 384

_BLENDER_RENDER_CODE = r"""
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

args = json.loads(Path(sys.argv[-1]).read_text(encoding="utf-8"))
glb_path = args["glb_path"]
out_dir = Path(args["out_dir"])
res = int(args["resolution"])
out_dir.mkdir(parents=True, exist_ok=True)

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=glb_path)

meshes = [o for o in bpy.data.objects if o.type == "MESH"]
if not meshes:
    raise RuntimeError(f"No mesh objects in {glb_path}")

# Uniformly normalize scale & center at (0, 0, 0.5) WITHOUT rotating any axis
mn = Vector((1e9, 1e9, 1e9))
mx = Vector((-1e9, -1e9, -1e9))
for o in meshes:
    for corner in o.bound_box:
        wc = o.matrix_world @ Vector(corner)
        mn = Vector((min(mn.x, wc.x), min(mn.y, wc.y), min(mn.z, wc.z)))
        mx = Vector((max(mx.x, wc.x), max(mx.y, wc.y), max(mx.z, wc.z)))

center = (mn + mx) * 0.5
size = mx - mn
max_dim = max(size.x, size.y, size.z, 1e-4)
scale = 1.0 / max_dim
target_center = Vector((0.0, 0.0, 0.5))

parent = bpy.data.objects.new("_NormRoot", None)
bpy.context.scene.collection.objects.link(parent)
for o in meshes:
    if o.parent is None:
        o.parent = parent
parent.scale = (scale, scale, scale)
parent.location = target_center - (center * scale)

# Identical neutral studio clay material across all 4 rows
clay = bpy.data.materials.new("Mat_Forge3D_StudioClay")
clay.use_nodes = True
bsdf = clay.node_tree.nodes.get("Principled BSDF")
if bsdf:
    bsdf.inputs["Base Color"].default_value = (0.64, 0.65, 0.67, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Roughness"].default_value = 0.52

for o in meshes:
    o.data.materials.clear()
    o.data.materials.append(clay)
    for p in o.data.polygons:
        p.use_smooth = True

scene = bpy.context.scene
scene.render.engine = "BLENDER_EEVEE"
scene.render.resolution_x = res
scene.render.resolution_y = res
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGB"

scene.world = bpy.data.worlds.new("_StudioWorld")
scene.world.use_nodes = True
bg = scene.world.node_tree.nodes.get("Background")
if bg:
    bg.inputs["Color"].default_value = (0.12, 0.13, 0.15, 1.0)
    bg.inputs["Strength"].default_value = 0.85

# Identical 3-point neutral studio lighting
for idx, (energy, rot_deg) in enumerate(((2.8, (50, 0, 35)), (1.7, (55, 0, -145)), (1.4, (75, 0, 125)))):
    ld = bpy.data.lights.new(f"_Sun_{idx}", type="SUN")
    ld.energy = energy
    lo = bpy.data.objects.new(f"_Sun_{idx}", ld)
    lo.rotation_euler = tuple(math.radians(a) for a in rot_deg)
    scene.collection.objects.link(lo)

cd = bpy.data.cameras.new("_OrthoCam")
cd.type = "ORTHO"
cd.ortho_scale = 1.28
cd.clip_start = 0.01
cd.clip_end = 20.0
co = bpy.data.objects.new("_OrthoCam", cd)
scene.collection.objects.link(co)
scene.camera = co

dist = 3.0
views = [
    ("front", (0.0, -dist, 0.5), (90.0, 0.0, 0.0)),
    ("back", (0.0, dist, 0.5), (90.0, 0.0, 180.0)),
    ("left", (dist, 0.0, 0.5), (90.0, 0.0, 90.0)),
    ("right", (-dist, 0.0, 0.5), (90.0, 0.0, -90.0)),
    ("hero", (dist * 0.62, -dist * 0.68, 0.5 + dist * 0.44), None),
]

for key, loc, rot in views:
    co.location = loc
    if rot is None:
        direction = target_center - Vector(loc)
        co.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    else:
        co.rotation_euler = tuple(math.radians(a) for a in rot)
    scene.render.filepath = str(out_dir / f"{key}.png")
    bpy.ops.render.render(write_still=True)
"""


def _load_font(size: int, bold: bool = False):
    candidates = (
        [r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\arialbd.ttf"]
        if bold
        else [r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf"]
    )
    for fp in candidates:
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                pass
    return ImageFont.load_default()


def main() -> int:
    res_json = PROJECT_DIR / "benchmark_results.json"
    data = json.loads(res_json.read_text(encoding="utf-8"))

    RENDERS_DIR.mkdir(parents=True, exist_ok=True)
    gt_stats = data["ground_truth"]["stats"]
    rows = [
        {
            "key": "00_original",
            "title": "1. Original Test Object",
            "subtitle": f"Procedural Ground Truth\n{gt_stats.get('vertex_count', 0):,} verts / {gt_stats.get('triangle_count', 0):,} tris",
            "glb": data["ground_truth"]["glb_path"],
        }
    ]
    for idx, bm in enumerate(data["benchmarks"], start=2):
        val = bm["validation"]
        rows.append(
            {
                "key": bm["id"],
                "title": f"{idx}. {bm['title']}",
                "subtitle": (
                    f"{len(bm['views_used'])} view(s) | {bm['num_inference_steps']} steps | octree {bm['octree_resolution']}\n"
                    f"{val['vertex_count']:,} verts / {val['triangle_count']:,} tris\n"
                    f"Infer {bm['inference_seconds']:.1f}s + MC {bm['mesh_extraction_seconds']:.1f}s = {bm['total_generation_seconds']:.1f}s\n"
                    f"Peak VRAM: {bm['peak_vram_mb']:.0f} MiB"
                ),
                "glb": bm["export_glb_path"],
            }
        )

    col_labels = [
        ("front", "Front (-Y)  •  Blue Prow"),
        ("back", "Back (+Y)  •  Red Dorsal Fin"),
        ("left", "Left (+X)  •  Long Cannon Arm"),
        ("right", "Right (-X)  •  Low Shield"),
        ("hero", "3/4 Hero Isometric"),
    ]

    with tempfile.TemporaryDirectory(prefix="forge3d_cmp_") as td:
        tmp = Path(td)
        b_script = tmp / "render_row.py"
        b_script.write_text(_BLENDER_RENDER_CODE, encoding="utf-8")

        for row in rows:
            row_out = RENDERS_DIR / f"clay_{row['key']}"
            cfg_path = tmp / f"{row['key']}.json"
            cfg_path.write_text(
                json.dumps({"glb_path": row["glb"], "out_dir": str(row_out), "resolution": TILE_SIZE}),
                encoding="utf-8",
            )
            print(f"Rendering neutral clay views for {row['title']}…", flush=True)
            proc = subprocess.run(
                [str(BLENDER_EXE), "--background", "--python", str(b_script), "--", str(cfg_path)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            if proc.returncode != 0:
                print(proc.stdout[-1500:])
                print(proc.stderr[-1500:])
                raise RuntimeError(f"Blender clay render failed for {row['key']}")
            row["render_dir"] = row_out

    # Composite labeled 4x5 comparison grid
    left_margin = 290
    header_h = 84
    col_header_h = 36
    pad = 8
    total_w = left_margin + len(col_labels) * (TILE_SIZE + pad) + pad
    total_h = header_h + col_header_h + len(rows) * (TILE_SIZE + pad) + pad

    canvas = Image.new("RGB", (total_w, total_h), (20, 22, 26))
    draw = ImageDraw.Draw(canvas)
    f_title = _load_font(22, bold=True)
    f_sub = _load_font(14, bold=False)
    f_row_t = _load_font(16, bold=True)
    f_row_s = _load_font(13, bold=False)

    draw.text(
        (20, 16),
        "Forge3D Phase 2 — Hunyuan3D-2mv Asymmetric Reference Benchmark (Neutral Studio Clay)",
        font=f_title,
        fill=(235, 240, 245),
    )
    draw.text(
        (20, 48),
        "Identical orthographic cameras, 3-point lighting, uniform bbox normalization (zero axis rotation), and Mat_Forge3D_StudioClay.  Anatomical Left (+X) / Right (-X).",
        font=f_sub,
        fill=(152, 166, 178),
    )

    y_col = header_h
    for ci, (_k, lbl) in enumerate(col_labels):
        x0 = left_margin + pad + ci * (TILE_SIZE + pad)
        draw.rectangle((x0, y_col, x0 + TILE_SIZE, y_col + col_header_h - 4), fill=(30, 35, 42))
        draw.text((x0 + 10, y_col + 7), lbl, font=f_row_s, fill=(104, 211, 175))

    y0 = header_h + col_header_h
    for row in rows:
        # Row label card
        draw.rectangle((pad, y0, left_margin - 4, y0 + TILE_SIZE), fill=(27, 31, 37))
        draw.text((pad + 12, y0 + 24), row["title"], font=f_row_t, fill=(235, 240, 245))
        draw.multiline_text((pad + 12, y0 + 58), row["subtitle"], font=f_row_s, fill=(172, 184, 196), spacing=6)

        for ci, (ckey, _lbl) in enumerate(col_labels):
            x0 = left_margin + pad + ci * (TILE_SIZE + pad)
            tile_path = row["render_dir"] / f"{ckey}.png"
            im = Image.open(tile_path).convert("RGB")
            canvas.paste(im, (x0, y0))
            draw.rectangle((x0, y0, x0 + TILE_SIZE, y0 + TILE_SIZE), outline=(48, 55, 64), width=1)
        y0 += TILE_SIZE + pad

    grid_path = RENDERS_DIR / "phase2_clay_comparison_grid.png"
    canvas.save(grid_path, format="PNG")
    ARTIFACT_COPY.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(grid_path, ARTIFACT_COPY)
    print(f"SAVED COMPARISON GRID: {grid_path}", flush=True)
    print(f"COPIED ARTIFACT IMAGE: {ARTIFACT_COPY}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
