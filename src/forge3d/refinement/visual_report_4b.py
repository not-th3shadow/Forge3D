"""Standalone embedded HTML & Markdown visual proof report generator for Milestone 4B."""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from forge3d.inspection.comparison import OVERLAY_LEGEND_TEXT
from forge3d.inspection.renderer import InspectionRenderResult
from forge3d.refinement.visual_report import (
    _compose_panel,
    _crop_zoom,
    _draw_box,
    _load_rgb_on_bg,
    _make_diff_overlay,
    _make_remaining_ref_discrepancy,
    _make_split_zoom,
    _outcome_badge_cls,
    _png_to_data_uri,
)


def _render_weight_heatmap_tile(
    base_clay: Path,
    cameras_json_path: Path,
    view: str,
    heatmap_samples: list[list[float]] | None,
    protected_bboxes_norm: list[tuple[str, list[float]]] | None = None,
    target_bbox_norm: list[float] | None = None,
    tile_size: int = 320,
) -> Image.Image:
    """Overlay projected geodesic vertex weights (Red=Target, Yellow->Cyan=Falloff, Green=Locked)."""
    img = _load_rgb_on_bg(base_clay, tile_size)
    draw = ImageDraw.Draw(img, "RGBA")
    if heatmap_samples and cameras_json_path.exists():
        try:
            cd = json.loads(cameras_json_path.read_text(encoding="utf-8"))
            cam = (cd.get("cameras") or {}).get(view)
            norm = cd.get("normalization", {})
            if cam:
                ns = float(norm.get("scale", 1.0))
                no = np.asarray(norm.get("offset", [0.0, 0.0, 0.0]), dtype=np.float64)
                vm = np.asarray(cam["view_matrix"], dtype=np.float64)
                pm = np.asarray(cam["projection_matrix"], dtype=np.float64)
                arr = np.asarray(heatmap_samples, dtype=np.float64)
                pts = arr[:, :3]
                ws = arr[:, 3]
                lks = arr[:, 4]
                hom = np.hstack((pts * ns + no, np.ones((len(pts), 1), dtype=np.float64)))
                clip = (pm @ (vm @ hom.T)).T
                w_div = np.where(np.abs(clip[:, 3]) > 1e-8, clip[:, 3], 1.0)
                uu = (clip[:, 0] / w_div + 1.0) * 0.5 * tile_size
                vv = (1.0 - clip[:, 1] / w_div) * 0.5 * tile_size
                # Draw locked first (small translucent green), then falloff, then target on top
                for i in range(len(pts)):
                    px, py = int(uu[i]), int(vv[i])
                    if not (0 <= px < tile_size and 0 <= py < tile_size):
                        continue
                    if lks[i] > 0.5:
                        draw.ellipse((px - 1, py - 1, px + 1, py + 1), fill=(52, 210, 120, 95))
                for i in range(len(pts)):
                    if lks[i] > 0.5:
                        continue
                    px, py = int(uu[i]), int(vv[i])
                    if not (0 <= px < tile_size and 0 <= py < tile_size):
                        continue
                    wt = float(ws[i])
                    if wt >= 0.80:
                        col = (248, 66, 54, 210)
                    elif wt >= 0.45:
                        col = (250, 178, 42, 190)
                    else:
                        col = (56, 200, 238, 170)
                    draw.ellipse((px - 2, py - 2, px + 2, py + 2), fill=col)
        except Exception:
            pass
    if target_bbox_norm and len(target_bbox_norm) == 4:
        _draw_box(img, target_bbox_norm, (245, 175, 45), "TARGET", width=2)
    for plbl, pb in protected_bboxes_norm or []:
        if len(pb) == 4:
            _draw_box(img, pb, (60, 210, 125), plbl[:10], width=2)
    return img


def _make_split_wireframe(before_wire: Path, after_wire: Path, bbox_norm: list[float], size: int = 320) -> Image.Image:
    wb = _load_rgb_on_bg(before_wire, size=512, bg=(220, 224, 230))
    wa = _load_rgb_on_bg(after_wire, size=512, bg=(220, 224, 230))
    zb = _crop_zoom(wb, bbox_norm, pad_frac=0.32, out_size=size)
    za = _crop_zoom(wa, bbox_norm, pad_frac=0.32, out_size=size)
    half = size // 2
    comp = Image.new("RGB", (size, size), (220, 224, 230))
    comp.paste(zb.crop((0, 0, half, size)), (0, 0))
    comp.paste(za.crop((half, 0, size, size)), (half, 0))
    draw = ImageDraw.Draw(comp)
    draw.line([(half, 0), (half, size)], fill=(235, 120, 30), width=2)
    draw.rectangle((4, 4, 62, 20), fill=(25, 28, 34))
    draw.text((8, 6), "BEFORE", fill=(240, 175, 110))
    draw.rectangle((size - 56, 4, size - 4, 20), fill=(25, 28, 34))
    draw.text((size - 50, 6), "AFTER", fill=(130, 235, 165))
    return comp


def _make_normal_curvature_tile(
    before_norm: Path,
    after_norm: Path,
    size: int = 320,
) -> Image.Image:
    """Render Before | After clay normal-gradient heatmap (strictly clay geometry, never RGB ref)."""
    import cv2

    def _grad_rgb(np_path: Path) -> np.ndarray:
        if not np_path.exists():
            return np.full((size, size, 3), 30, dtype=np.uint8)
        im = cv2.imread(str(np_path), cv2.IMREAD_UNCHANGED)
        if im is None:
            return np.full((size, size, 3), 30, dtype=np.uint8)
        alpha = im[:, :, 3] > 20 if (im.ndim == 3 and im.shape[2] == 4) else np.ones(im.shape[:2], dtype=bool)
        bgr = im[:, :, :3].astype(np.float32) if im.ndim == 3 else cv2.cvtColor(im, cv2.COLOR_GRAY2BGR).astype(np.float32)
        gx = cv2.Sobel(bgr, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(bgr, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.linalg.norm(gx, axis=2) + np.linalg.norm(gy, axis=2)
        mag = np.where(alpha, np.clip(mag * 1.4, 0.0, 255.0), 0.0).astype(np.uint8)
        heat = cv2.applyColorMap(mag, cv2.COLORMAP_INFERNO)
        heat[~alpha] = (28, 31, 37)
        rgb = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
        return cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)

    gb = _grad_rgb(before_norm)
    ga = _grad_rgb(after_norm)
    half = size // 2
    out = np.empty((size, size, 3), dtype=np.uint8)
    out[:, :half] = gb[:, :half]
    out[:, half:] = ga[:, half:]
    img = Image.fromarray(out)
    draw = ImageDraw.Draw(img)
    draw.line([(half, 0), (half, size)], fill=(250, 200, 60), width=2)
    draw.rectangle((4, 4, 62, 20), fill=(25, 28, 34))
    draw.text((8, 6), "BEFORE", fill=(240, 175, 110))
    draw.rectangle((size - 56, 4, size - 4, 20), fill=(25, 28, 34))
    draw.text((size - 50, 6), "AFTER", fill=(130, 235, 165))
    return img


def build_deformation_panel(
    *,
    title: str,
    subtitle: str,
    view: str,
    before_ren: InspectionRenderResult,
    after_ren: InspectionRenderResult,
    out_path: Path,
    reference_image: Path | None = None,
    heatmap_samples: list[list[float]] | None = None,
    target_bbox_norm: list[float] | None = None,
    protected_bboxes_norm: list[tuple[str, list[float]]] | None = None,
    tile_size: int = 320,
    include_normal_diagnostic: bool = False,
) -> Path:
    """Create 8-tile (or 9-tile with clay normal-gradient) frozen-camera proof panel."""
    b_clay = before_ren.get_pass(view, "clay") or Path("")
    a_clay = after_ren.get_pass(view, "clay") or Path("")
    b_wire = before_ren.get_pass(view, "wireframe")
    a_wire = after_ren.get_pass(view, "wireframe")
    b_norm = before_ren.get_pass(view, "normal")
    a_norm = after_ren.get_pass(view, "normal")

    tiles: list[tuple[str, Image.Image]] = []
    if reference_image is not None and reference_image.exists():
        tiles.append((f"Reference ({view})", _load_rgb_on_bg(reference_image, tile_size)))
    tiles.append((f"Before / Defective ({view})", _load_rgb_on_bg(b_clay, tile_size)))
    tiles.append((
        "Mask Heatmap (Red=Tgt, Cyan=Fall, Grn=Lock)",
        _render_weight_heatmap_tile(
            b_clay, before_ren.cameras_json_path, view, heatmap_samples,
            protected_bboxes_norm, target_bbox_norm, tile_size,
        ),
    ))
    tiles.append((f"After / Refined ({view})", _load_rgb_on_bg(a_clay, tile_size)))
    tiles.append(("Before/After Diff (Frozen Cam)", _make_diff_overlay(b_clay, a_clay, tile_size)))
    if reference_image is not None and reference_image.exists():
        tiles.append((
            OVERLAY_LEGEND_TEXT,
            _make_remaining_ref_discrepancy(reference_image, a_clay, tile_size),
        ))
    zoom_box = target_bbox_norm if (target_bbox_norm and len(target_bbox_norm) == 4) else [0.18, 0.18, 0.82, 0.82]
    tiles.append(("Magnified Close-Up (Before | After)", _make_split_zoom(b_clay, a_clay, zoom_box, tile_size)))
    if b_wire and b_wire.exists() and a_wire and a_wire.exists():
        tiles.append(("Wireframe (Before | After)", _make_split_wireframe(b_wire, a_wire, zoom_box, tile_size)))
    if include_normal_diagnostic and b_norm and b_norm.exists() and a_norm and a_norm.exists():
        tiles.append(("Clay Normal-Grad (Before | After)", _make_normal_curvature_tile(b_norm, a_norm, tile_size)))

    return _compose_panel(title, subtitle, tiles, out_path, tile_size=tile_size, max_cols=4)


def _table_html(title: str, headers: list[str], rows: list[list[str]]) -> str:
    if not rows:
        return ""
    th = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    tr = []
    for r in rows:
        tr.append("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>")
    return f"<h2>{html.escape(title)}</h2><table><thead><tr>{th}</tr></thead><tbody>{''.join(tr)}</tbody></table>"


def export_milestone4b_reports(
    *,
    out_dir: Path,
    summary_data: dict[str, Any],
    panels: list[dict[str, Any]],
    report_stem: str = "milestone4b_report",
) -> tuple[Path, Path]:
    """Export standalone base64-embedded HTML and Markdown Milestone 4B validation reports."""
    out_dir.mkdir(parents=True, exist_ok=True)
    html_path = out_dir / f"{report_stem}.html"
    md_path = out_dir / f"{report_stem}.md"

    def _badge(val: str) -> str:
        return f"<span class='badge {_outcome_badge_cls(val)}'>{html.escape(val)}</span>"

    def _rows_for(key: str) -> list[list[str]]:
        out = []
        for r in summary_data.get(key, []):
            out.append([
                f"<code>{html.escape(str(r.get('name', '')))}</code>",
                html.escape(str(r.get("kind", ""))),
                _badge(str(r.get("outcome", ""))),
                _badge(str(r.get("status", ""))),
                str(r.get("iou_delta_txt", "")),
                str(r.get("locked_disp", "")),
                html.escape(str(r.get("detail", ""))),
            ])
        return out

    headers = ["Case", "Kind", "Outcome", "Status", "IoU Delta", "Locked Disp", "Detail"]
    sections_html = [
        _table_html("1. Controlled Milestone 4B Fixtures (15 Cases)", headers, _rows_for("dev_cases")),
        _table_html("2. Milestone 4A.1 Residual Seam Cleanup", headers, _rows_for("residual_cases")),
        _table_html("3. Deliberately Unsafe Candidate Rollbacks (7 Cases)", headers, _rows_for("unsafe_cases")),
        _table_html("4. Fresh Holdout Suite (Frozen Code — Reported Separately)", headers, _rows_for("holdout_cases")),
        _table_html("5. Real-World Read-Only Audit & Disposable-Copy Experiments", headers, _rows_for("real_world_cases")),
    ]

    # Candidate comparison table
    cand_rows = []
    for cr in summary_data.get("candidate_comparisons", []):
        cand_rows.append([
            f"<code>{html.escape(cr['case'])}</code>",
            f"<code>{html.escape(cr['candidate'])}</code>",
            "YES" if cr["passed"] else "NO",
            f"{cr['score']:.3f}" if cr["score"] is not None else "N/A (blocked)",
            f"{cr['iou_delta']:+.4f}",
            f"{cr['locked_disp']:.6f}",
            html.escape(cr.get("note", "")),
        ])
    sections_html.append(
        _table_html(
            "6. Multi-Candidate Comparison Log",
            ["Case", "Candidate", "Safety Gates", "Rank Score", "IoU Δ", "Locked Disp", "Reason / Winner"],
            cand_rows,
        )
    )

    panels_html = []
    for p in panels:
        pp = Path(p["path"])
        src = _png_to_data_uri(pp) if pp.exists() else ""
        panels_html.append(
            "<section class='card'>"
            f"<h3>{html.escape(p['title'])}</h3>"
            f"<p class='cap'>{html.escape(p.get('caption', ''))}</p>"
            f"<img src='{src}' alt='{html.escape(p['title'])}' />"
            "</section>"
        )

    perf = summary_data.get("performance", {})
    html_doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Forge3D Milestone 4B Proof Report (Standalone)</title>
<style>
  body {{ font-family: -apple-system, Segoe UI, sans-serif; background:#15181d; color:#e5eaf0; margin:24px; }}
  h1 {{ margin-bottom:4px; }}
  h2 {{ margin-top:26px; font-size:18px; color:#dce6f5; }}
  .meta {{ color:#9aa7b8; margin-bottom:20px; }}
  table {{ width:100%; border-collapse:collapse; margin-bottom:22px; font-size:12.5px; }}
  th, td {{ border:1px solid #2b313c; padding:7px 9px; text-align:left; }}
  th {{ background:#1f242d; }}
  .badge {{ padding:2px 8px; border-radius:4px; font-weight:600; font-size:11.5px; white-space:nowrap; }}
  .badge.ok {{ background:#1f4d35; color:#9af0be; }}
  .badge.warn {{ background:#5c3a1a; color:#ffd09a; }}
  .badge.err {{ background:#5c2020; color:#ffaaaa; }}
  .card {{ background:#1c2027; border:1px solid #2b313c; border-radius:8px; padding:14px; margin-bottom:18px; }}
  .card img {{ max-width:100%; border-radius:4px; }}
  .cap {{ color:#a9b6c7; font-size:13px; margin-top:4px; }}
  code {{ background:#232833; padding:1px 5px; border-radius:3px; }}
</style>
</head>
<body>
  <h1>Forge3D — Milestone 4B Protected Deformation &amp; Silhouette Correction Proof</h1>
  <div class="meta">
    Status: <b>{html.escape(str(summary_data.get('overall_status')))}</b> ·
    Originals Intact: <b>{summary_data.get('all_originals_intact')}</b> ·
    AI-Only Authorized: <b>{summary_data.get('ai_only_authorized_count', 0)}</b> ·
    Total Wall: <b>{perf.get('total_wall_seconds', 0)}s</b> ·
    Peak RSS: <b>{perf.get('max_peak_rss_mb', 0)} MiB</b> ·
    Standalone Embedded HTML
  </div>
  {"".join(sections_html)}
  <h2>Visual Before/After Comparisons (Frozen Cameras &amp; Heatmaps)</h2>
  {"".join(panels_html)}
</body>
</html>
"""
    html_path.write_text(html_doc, encoding="utf-8")

    # Markdown report
    md_lines = [
        "# Forge3D — Milestone 4B Protected Deformation, Silhouette Correction & Residual Cleanup Report",
        "",
        f"**Overall Status**: `{summary_data.get('overall_status')}`  ",
        f"**Originals Intact**: `{summary_data.get('all_originals_intact')}`  ",
        f"**Total Wall**: `{perf.get('total_wall_seconds', 0)}s`  ",
        "",
    ]
    for sec_title, key in (
        ("Controlled Milestone 4B Fixtures", "dev_cases"),
        ("Milestone 4A.1 Residual Seam Cleanup", "residual_cases"),
        ("Deliberately Unsafe Candidate Rollbacks", "unsafe_cases"),
        ("Fresh Holdout Suite (Separate)", "holdout_cases"),
        ("Real-World Audit & Disposable-Copy Experiments", "real_world_cases"),
    ):
        items = summary_data.get(key, [])
        if not items:
            continue
        md_lines.extend([
            f"## {sec_title}", "",
            "| Case | Kind | Outcome | Status | IoU Delta | Locked Disp | Detail |",
            "| --- | --- | --- | :---: | --- | --- | --- |",
        ])
        for r in items:
            md_lines.append(
                f"| `{r.get('name','')}` | {r.get('kind','')} | `{r.get('outcome','')}` | **{r.get('status','')}** | "
                f"{r.get('iou_delta_txt','')} | {r.get('locked_disp','')} | {r.get('detail','')} |"
            )
        md_lines.append("")
    md_lines.extend(["## Visual Comparisons", ""])
    for p in panels:
        md_lines.extend([f"### {p['title']}", "", p.get("caption", ""), "", f"![{p['title']}]({Path(p['path']).name})", ""])
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    return html_path, md_path
