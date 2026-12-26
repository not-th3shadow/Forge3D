"""Read-only Milestone 3A-3C baseline audit across all configured Forge3D benchmark projects.

Strictly READ-ONLY against H:\\Forge3D\\Projects\\*. Writes all rendered images,
overlays, JSON reports, and HTML reports into the artifact scratch directory.
"""

from __future__ import annotations

import json
from pathlib import Path

from forge3d.config.settings import AppSettings
from forge3d.core.models import AssetCategory
from forge3d.inspection.comparison import compare_references_to_renders, comparison_to_findings
from forge3d.inspection.exporter import export_report_html, export_report_json
from forge3d.inspection.geometry import GeometryCheckConfig, geometry_result_to_findings, inspect_mesh_geometry
from forge3d.inspection.regions import build_default_geometric_regions, project_bbox_to_3d_surface
from forge3d.inspection.renderer import CORE_ORTHO_VIEWS, InspectionRenderConfig, render_inspection_for_mesh
from forge3d.inspection.schemas import InspectionReport
from forge3d.inspection.scoring import compute_quality_scorecard
from forge3d.blender.detector import resolve_blender_executable

OUT_ROOT = Path(r"C:\Users\Dylan\.gemini\antigravity\brain\aef7a2ff-d318-4e6a-b6fe-bfb2813b5fb9\scratch\readonly_audit")

PROJECT_SPECS = [
    ("Treasure Chest Test", AssetCategory.PROP),
    ("Drake Creature Test", AssetCategory.ORGANIC),
    ("Scout Human Test", AssetCategory.CHARACTER),
    ("Scout Head Test", AssetCategory.CHARACTER),
]


def main() -> int:
    settings = AppSettings.load()
    projects_root = Path(settings.default_projects_dir)
    blender_exe = settings.blender_executable or resolve_blender_executable()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    summary_rows = []

    for name, cat in PROJECT_SPECS:
        pdir = projects_root / name
        if not pdir.exists():
            print(f"[SKIP] Missing project: {pdir}")
            continue
        meta = json.loads((pdir / "project.json").read_text(encoding="utf-8"))
        mesh_p = pdir / meta["active_model_rel_path"]
        refs = {}
        for r in meta.get("references", []):
            rp = pdir / r["processed_rel_path"]
            if not rp.exists():
                rp = pdir / r["original_rel_path"]
            if rp.exists():
                refs[r["slot"]] = rp

        safe_tag = name.lower().replace(" ", "_")
        proj_out = OUT_ROOT / safe_tag
        proj_out.mkdir(parents=True, exist_ok=True)
        print(f"=== Auditing {name} ({cat.value}) -> {mesh_p.name} ===", flush=True)

        geo = inspect_mesh_geometry(mesh_p, config=GeometryCheckConfig(check_self_intersections=True))
        ren = render_inspection_for_mesh(
            mesh_p,
            blender_exe,
            proj_out / "renders",
            config=InspectionRenderConfig(
                views=list(CORE_ORTHO_VIEWS) + ["front_left_3q", "front_right_3q"],
                passes=["clay", "silhouette", "depth", "normal"],
                resolution=512,
                camera_type="ORTHO",
            ),
        )
        comp = compare_references_to_renders(refs, ren.files, proj_out / "overlays")
        findings = geometry_result_to_findings(geo) + comparison_to_findings(comp)
        for f in findings:
            if f.bbox_2d_norm and f.view_name:
                fidx, vidx, gb, _bb, _pc = project_bbox_to_3d_surface(
                    mesh_p, ren.cameras_json_path, f.view_name, f.bbox_2d_norm, depth_png_path=ren.get_pass(f.view_name, "depth")
                )
                if fidx:
                    f.affected_face_indices = fidx[:200]
                    f.focus_bounds_gltf = gb
        sc = compute_quality_scorecard(geo, comp, findings, vision_ran=False)
        rep = InspectionReport(
            project_name=name,
            mesh_path=str(mesh_p),
            mesh_sha256=geo.mesh_sha256,
            mesh_version_id=geo.mesh_sha256[:12],
            asset_category=cat,
            inspection_mode="baseline_deterministic",
            render_cache_dir=str(ren.output_dir),
            render_resolution=512,
            rendered_views=ren.files,
            geometry=geo,
            comparison=comp,
            regions=build_default_geometric_regions(mesh_p, cat, geo.mesh_sha256[:12]),
            findings=findings,
            scorecard=sc,
            vision_status="skipped_no_model",
        )
        export_report_json(rep, proj_out / "report.json")
        export_report_html(rep, proj_out / "report.html")
        row = {
            "project": name,
            "category": cat.value,
            "verts": geo.vertex_count,
            "tris": geo.triangle_count,
            "components": geo.disconnected_components,
            "floaters": geo.small_floater_count,
            "non_manifold": geo.non_manifold_edge_count,
            "boundary": geo.boundary_edge_count,
            "degen": geo.degenerate_triangle_count,
            "watertight": geo.watertight,
            "geo_time_s": geo.analysis_seconds,
            "render_time_s": ren.duration_seconds,
            "mean_iou": comp.mean_silhouette_iou,
            "mean_prop": comp.mean_proportion_agreement,
            "ref_lr_asym": comp.asymmetry.ref_lr_asymmetry_score,
            "ren_lr_asym": comp.asymmetry.render_lr_asymmetry_score,
            "pot_dup_asym": comp.asymmetry.potential_mirrored_duplication,
            "findings": len(findings),
            "mesh_integrity": sc.get("mesh_integrity").display_text if sc.get("mesh_integrity") else "N/A",
            "report_html": str(proj_out / "report.html"),
        }
        summary_rows.append(row)
        print("  ", json.dumps(row), flush=True)

    (OUT_ROOT / "summary.json").write_text(json.dumps(summary_rows, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
