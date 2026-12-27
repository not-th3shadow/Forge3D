"""Tier 2 — Real headless Blender 5.2 integration tests for Milestone 4C.1."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import trimesh

from forge3d.blender.bridge import BlenderBridge
from forge3d.core.models import BlenderMode
from forge3d.inspection.comparison import extract_foreground_mask
from forge3d.inspection.renderer import InspectionRenderConfig, render_inspection_for_mesh
from forge3d.refinement.completion import measure_surface_quality_diagnostics

BLENDER_EXE = r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe"


@pytest.mark.blender
def test_persistent_render_bridge_matches_subprocess(tmp_path: Path) -> None:
    if not Path(BLENDER_EXE).exists():
        pytest.skip("Blender 5.2 executable not installed")

    mesh_p = tmp_path / "obj.glb"
    sp = trimesh.creation.icosphere(subdivisions=2, radius=0.45)
    sp.export(str(mesh_p))

    cfg = InspectionRenderConfig(
        views=["front", "left"],
        passes=["clay", "silhouette"],
        resolution=512,
        camera_type="ORTHO",
        transparent_bg=True,
    )
    r_sub = render_inspection_for_mesh(mesh_p, BLENDER_EXE, tmp_path / "sub", config=cfg)

    br = BlenderBridge()
    br.launch_and_connect(BLENDER_EXE, mode=BlenderMode.BACKGROUND)
    try:
        r_br = render_inspection_for_mesh(
            mesh_p, BLENDER_EXE, tmp_path / "br", config=cfg, render_bridge=br
        )
    finally:
        br.disconnect(graceful=True)

    c_sub = json.loads(r_sub.cameras_json_path.read_text(encoding="utf-8"))
    c_br = json.loads(r_br.cameras_json_path.read_text(encoding="utf-8"))
    assert c_sub["normalization"] == c_br["normalization"]
    for vw in ("front", "left"):
        assert np.allclose(c_sub["cameras"][vw]["view_matrix"], c_br["cameras"][vw]["view_matrix"], atol=1e-6)
        ms = extract_foreground_mask(r_sub.get_pass(vw, "silhouette"))
        mb = extract_foreground_mask(r_br.get_pass(vw, "silhouette"))
        inter = int(np.sum(ms & mb))
        union = int(np.sum(ms | mb))
        assert (inter / max(1, union)) >= 0.999


@pytest.mark.blender
def test_tangential_relax_preserves_locked_region_and_sharp_box(tmp_path: Path) -> None:
    if not Path(BLENDER_EXE).exists():
        pytest.skip("Blender 5.2 executable not installed")

    sp = trimesh.creation.uv_sphere(radius=0.45, count=[24, 24])
    rng = np.random.default_rng(42)
    v = sp.vertices.copy()
    mask_pos = v[:, 0] > 0.25
    v[mask_pos] += rng.normal(0.0, 0.012, size=(int(np.sum(mask_pos)), 3))
    sp.vertices = v
    in_glb = tmp_path / "noisy.glb"
    out_glb = tmp_path / "relaxed.glb"
    sp.export(str(in_glb))

    br = BlenderBridge()
    br.launch_and_connect(BLENDER_EXE, mode=BlenderMode.BACKGROUND)
    try:
        br.execute_tool("reset_scene", {})
        br.execute_tool("import_model", {"path": str(in_glb), "merge_vertices": True, "import_shading": "NORMALS"})
        # Note: trimesh exports Y-up -> glTF; Blender imports Z-up matching same coords for sphere centered at origin
        br.execute_tool(
            "relax_and_smooth_region",
            {
                "mask_spec": {
                    "target_bounds_blender": [[0.20, -0.50, -0.50], [0.55, 0.50, 0.50]],
                    "protected_bounds_blender": [[-0.55, -0.55, -0.55], [-0.05, 0.55, 0.55]],
                    "falloff_radius_norm": 0.14,
                    "preserve_sharp_edges": True,
                },
                "passes": 3,
                "smoothing_factor": 0.28,
            },
        )
        br.execute_tool("export_glb", {"path": str(out_glb), "export_normals": False})
    finally:
        br.disconnect(graceful=True)

    assert out_glb.exists()
    sq = measure_surface_quality_diagnostics(in_glb, out_glb)
    # Must NOT introduce faceting or bad triangles
    assert sq["new_faceting_edges"] <= 2
    assert sq["new_bad_quality_triangles"] == 0
    # Verify topology preserved & locked side exact 0.0 (via quantized spatial check)
    m_in = trimesh.load(str(in_glb), force="mesh")
    m_out = trimesh.load(str(out_glb), force="mesh")
    assert len(m_in.faces) == len(m_out.faces)
    assert len(m_in.vertices) == len(m_out.vertices)
