"""Visual before/after proof generator for Milestone 4A (HTML + Markdown + PNG comparison panels).

Uses identical Blender inspection cameras & pipeline_version=3 clay lighting for honest comparisons.
"""

from __future__ import annotations

import base64
import html
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from forge3d.inspection.comparison import (
    _align_render_to_reference,
    extract_foreground_mask,
)
from forge3d.inspection.renderer import (
    InspectionRenderConfig,
    InspectionRenderResult,
    render_inspection_for_mesh,
)
from forge3d.refinement.transaction import build_fixed_normalization


def _load_rgb_on_bg(path: Path, size: int = 384, bg: tuple[int, int, int] = (46, 50, 58)) -> Image.Image:
    if not path.exists():
        img = Image.new("RGB", (size, size), bg)
        draw = ImageDraw.Draw(img)
        draw.text((16, size // 2 - 8), "N/A", fill=(200, 200, 200))
        return img
    with Image.open(path) as im:
        rgba = im.convert("RGBA")
        canvas = Image.new("RGBA", rgba.size, (*bg, 255))
        comp = Image.alpha_composite(canvas, rgba).convert("RGB")
        if comp.size != (size, size):
            comp = comp.resize((size, size), Image.Resampling.LANCZOS)
        return comp


def _draw_box(
    img: Image.Image,
    bbox_norm: list[float],
    color: tuple[int, int, int],
    label: str = "",
    width: int = 3,
) -> None:
    w, h = img.size
    x0, y0, x1, y1 = bbox_norm
    rect = (int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h))
    draw = ImageDraw.Draw(img)
    draw.rectangle(rect, outline=color, width=width)
    if label:
        draw.rectangle((rect[0], max(0, rect[1] - 18), rect[0] + len(label) * 7 + 8, max(18, rect[1])), fill=color)
        draw.text((rect[0] + 4, max(2, rect[1] - 15)), label, fill=(15, 18, 22))


def _make_diff_overlay(before_clay: Path, after_clay: Path, size: int = 384) -> Image.Image:
    """Highlight pixel differences between Before and After renders (Green=new/restored, Red=removed)."""
    b_im = np.asarray(_load_rgb_on_bg(before_clay, size=size), dtype=np.int16)
    a_im = np.asarray(_load_rgb_on_bg(after_clay, size=size), dtype=np.int16)
    diff = np.max(np.abs(a_im - b_im), axis=2)
    out = (a_im * 0.65).astype(np.uint8)
    # Removed/changed pixels highlighted cleanly
    changed = diff > 14
    out[changed] = (255, 140, 48)
    if before_clay.exists() and after_clay.exists():
        mb = cv2.resize(extract_foreground_mask(before_clay).astype(np.uint8) * 255, (size, size), interpolation=cv2.INTER_NEAREST) > 127
        ma = cv2.resize(extract_foreground_mask(after_clay).astype(np.uint8) * 255, (size, size), interpolation=cv2.INTER_NEAREST) > 127
        removed = mb & (~ma)
        added = ma & (~mb)
        out[removed] = (235, 72, 62)   # Red = removed solid
        out[added] = (62, 215, 128)    # Green = added/filled solid
    return Image.fromarray(out)


def _make_remaining_ref_discrepancy(
    reference_image: Path,
    after_clay: Path,
    size: int = 384,
) -> Image.Image:
    """Visualize remaining discrepancy vs reference using canonical semantics (Red=Missing, Blue=Excess)."""
    from forge3d.inspection.comparison import OVERLAY_EXCESS_RGBA, OVERLAY_MISSING_RGBA

    base = np.asarray(_load_rgb_on_bg(after_clay, size=size), dtype=np.uint8).copy()
    if not reference_image.exists() or not after_clay.exists():
        return Image.fromarray(base)
    ref_m = extract_foreground_mask(reference_image)
    ren_m = extract_foreground_mask(after_clay)
    aligned, _reg = _align_render_to_reference(ref_m, ren_m)
    ref_s = cv2.resize(ref_m.astype(np.uint8) * 255, (size, size), interpolation=cv2.INTER_NEAREST) > 127
    al_s = cv2.resize(aligned.astype(np.uint8) * 255, (size, size), interpolation=cv2.INTER_NEAREST) > 127
    out = (base.astype(np.float32) * 0.58).astype(np.uint8)
    extra = al_s & (~ref_s)
    missing = ref_s & (~al_s)
    out[missing] = OVERLAY_MISSING_RGBA[:3]  # Red = missing geometry (in ref, absent in model)
    out[extra] = OVERLAY_EXCESS_RGBA[:3]     # Blue = excess geometry (in model, absent in ref)
    return Image.fromarray(out)


def _crop_zoom(img: Image.Image, bbox_norm: list[float], pad_frac: float = 0.25, out_size: int = 360) -> Image.Image:
    w, h = img.size
    x0, y0, x1, y1 = bbox_norm
    bw = max(0.08, x1 - x0)
    bh = max(0.08, y1 - y0)
    cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
    half = max(bw, bh) * (0.5 + pad_frac)
    lx0 = int(max(0.0, cx - half) * w)
    ly0 = int(max(0.0, cy - half) * h)
    lx1 = int(min(1.0, cx + half) * w)
    ly1 = int(min(1.0, cy + half) * h)
    if lx1 - lx0 < 16 or ly1 - ly0 < 16:
        return img.resize((out_size, out_size), Image.Resampling.NEAREST)
    return img.crop((lx0, ly0, lx1, ly1)).resize((out_size, out_size), Image.Resampling.BICUBIC)


def _make_split_zoom(
    before_path: Path,
    after_path: Path,
    bbox_norm: list[float],
    size: int = 360,
) -> Image.Image:
    """Create a side-by-side split magnified close-up: left=Before, right=After."""
    src_b = _load_rgb_on_bg(before_path, size=512)
    src_a = _load_rgb_on_bg(after_path, size=512)
    zb = _crop_zoom(src_b, bbox_norm, pad_frac=0.30, out_size=size)
    za = _crop_zoom(src_a, bbox_norm, pad_frac=0.30, out_size=size)
    half = size // 2
    comp = Image.new("RGB", (size, size), (28, 31, 37))
    comp.paste(zb.crop((0, 0, half, size)), (0, 0))
    comp.paste(za.crop((half, 0, size, size)), (half, 0))
    draw = ImageDraw.Draw(comp)
    draw.line([(half, 0), (half, size)], fill=(250, 200, 60), width=2)
    draw.rectangle((4, 4, 62, 20), fill=(25, 28, 34))
    draw.text((8, 6), "BEFORE", fill=(240, 175, 110))
    draw.rectangle((size - 56, 4, size - 4, 20), fill=(25, 28, 34))
    draw.text((size - 50, 6), "AFTER", fill=(130, 235, 165))
    return comp


def _compose_panel(
    title: str,
    subtitle: str,
    tiles: list[tuple[str, Image.Image]],
    out_path: Path,
    tile_size: int = 320,
    max_cols: int = 4,
) -> Path:
    pad = 14
    hdr_h = 56
    lbl_h = 24
    cols = min(max(1, len(tiles)), max_cols)
    rows = (len(tiles) + cols - 1) // cols
    w = cols * tile_size + (cols + 1) * pad
    h = hdr_h + rows * (lbl_h + tile_size + pad) + pad
    canvas = Image.new("RGB", (w, h), (28, 31, 37))
    draw = ImageDraw.Draw(canvas)
    try:
        font_title = ImageFont.truetype("arial.ttf", 18)
        font_sub = ImageFont.truetype("arial.ttf", 13)
        font_lbl = ImageFont.truetype("arial.ttf", 12)
    except Exception:
        font_title = ImageFont.load_default()
        font_sub = font_title
        font_lbl = font_title

    draw.text((pad, 10), title, fill=(238, 242, 247), font=font_title)
    draw.text((pad, 33), subtitle, fill=(165, 178, 196), font=font_sub)
    for i, (lbl, im) in enumerate(tiles):
        r = i // cols
        c = i % cols
        x = pad + c * (tile_size + pad)
        y = hdr_h + r * (lbl_h + tile_size + pad)
        draw.text((x + 2, y), lbl, fill=(215, 224, 236), font=font_lbl)
        if im.size != (tile_size, tile_size):
            im = im.resize((tile_size, tile_size), Image.Resampling.LANCZOS)
        canvas.paste(im, (x, y + lbl_h))
        draw.rectangle((x - 1, y + lbl_h - 1, x + tile_size, y + lbl_h + tile_size), outline=(65, 72, 86), width=1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path


def render_comparison_pair(
    *,
    blender_executable: str,
    before_mesh: Path,
    after_mesh: Path,
    cache_root: Path,
    views: list[str] | None = None,
    resolution: int = 512,
    include_wireframe: bool = False,
    include_normal: bool = False,
    render_bridge: Any | None = None,
) -> tuple[InspectionRenderResult, InspectionRenderResult]:
    """Render before & after meshes with FROZEN identical camera framing and lighting."""
    req_views = views or ["front", "back", "left", "right", "front_left_3q"]
    passes = ["clay", "silhouette"]
    if include_wireframe:
        passes.append("wireframe")
    if include_normal:
        passes.append("normal")
    b_cfg = InspectionRenderConfig(
        views=req_views,
        passes=passes,
        resolution=resolution,
        camera_type="ORTHO",
        transparent_bg=True,
    )
    b_ren = render_inspection_for_mesh(
        before_mesh, blender_executable, cache_root / "before", config=b_cfg, render_bridge=render_bridge
    )
    fixed_norm = build_fixed_normalization(b_ren)
    a_cfg = InspectionRenderConfig(
        views=req_views,
        passes=passes,
        resolution=resolution,
        camera_type="ORTHO",
        transparent_bg=True,
        fixed_normalization=fixed_norm,
    )
    a_ren = render_inspection_for_mesh(
        after_mesh, blender_executable, cache_root / "after", config=a_cfg, render_bridge=render_bridge
    )
    return b_ren, a_ren


def build_repair_comparison_panel(
    *,
    title: str,
    subtitle: str,
    view: str,
    before_ren: InspectionRenderResult,
    after_ren: InspectionRenderResult,
    out_path: Path,
    reference_image: Path | None = None,
    target_bbox_norm: list[float] | None = None,
    protected_bboxes_norm: list[tuple[str, list[float]]] | None = None,
    tile_size: int = 320,
    include_wireframe_closeup: bool = True,
) -> Path:
    """Create detailed frozen-camera proof panel with reference discrepancy & close-ups."""
    b_clay = before_ren.get_pass(view, "clay") or Path("")
    a_clay = after_ren.get_pass(view, "clay") or Path("")
    a_wire = after_ren.get_pass(view, "wireframe")

    tiles: list[tuple[str, Image.Image]] = []
    if reference_image is not None and reference_image.exists():
        tiles.append((f"Reference ({view})", _load_rgb_on_bg(reference_image, tile_size)))

    tiles.append((f"Before / Defective ({view})", _load_rgb_on_bg(b_clay, tile_size)))

    annotated = _load_rgb_on_bg(b_clay, tile_size)
    if target_bbox_norm and len(target_bbox_norm) == 4:
        _draw_box(annotated, target_bbox_norm, (245, 175, 45), "TARGET")
    for plbl, pb in protected_bboxes_norm or []:
        if len(pb) == 4:
            _draw_box(annotated, pb, (60, 210, 125), plbl[:10])
    tiles.append(("Target (Amber) & Protected (Green)", annotated))

    tiles.append((f"After / Repaired ({view})", _load_rgb_on_bg(a_clay, tile_size)))
    tiles.append(("Before/After Diff (Frozen Cam)", _make_diff_overlay(b_clay, a_clay, tile_size)))

    if reference_image is not None and reference_image.exists():
        tiles.append((
            "Remaining Ref Discrep. (Red=Ex, Blue=Miss)",
            _make_remaining_ref_discrepancy(reference_image, a_clay, tile_size),
        ))

    zoom_box = target_bbox_norm if (target_bbox_norm and len(target_bbox_norm) == 4) else [0.2, 0.2, 0.8, 0.8]
    tiles.append(("Magnified Close-Up (Before | After)", _make_split_zoom(b_clay, a_clay, zoom_box, tile_size)))

    if include_wireframe_closeup and a_wire is not None and a_wire.exists():
        wire_im = _load_rgb_on_bg(a_wire, size=512, bg=(220, 224, 230))
        tiles.append(("Wireframe Close-Up (After)", _crop_zoom(wire_im, zoom_box, pad_frac=0.30, out_size=tile_size)))

    max_cols = 4 if len(tiles) > 5 else len(tiles)
    return _compose_panel(title, subtitle, tiles, out_path, tile_size=tile_size, max_cols=max_cols)


def build_rollback_comparison_panel(
    *,
    title: str,
    subtitle: str,
    view: str,
    pre_edit_ren: InspectionRenderResult,
    bad_attempt_ren: InspectionRenderResult | None,
    restored_ren: InspectionRenderResult,
    out_path: Path,
    protected_bboxes_norm: list[tuple[str, list[float]]] | None = None,
    tile_size: int = 360,
) -> Path:
    """Visual proof of automatic rollback: Pre-Edit | Rejected Bad Attempt | Restored | Pre-vs-Restored Diff."""
    pre_p = pre_edit_ren.get_pass(view, "clay") or Path("")
    res_p = restored_ren.get_pass(view, "clay") or Path("")

    tiles: list[tuple[str, Image.Image]] = [
        (f"Pre-Edit Checkpoint ({view})", _load_rgb_on_bg(pre_p, tile_size))
    ]
    if bad_attempt_ren is not None:
        bad_p = bad_attempt_ren.get_pass(view, "clay") or Path("")
        bad_im = _load_rgb_on_bg(bad_p, tile_size)
        for plbl, pb in protected_bboxes_norm or []:
            if len(pb) == 4:
                _draw_box(bad_im, pb, (235, 72, 62), f"HIT:{plbl[:8]}")
        tiles.append(("Rejected Bad Repair (Rolled Back)", bad_im))
    tiles.append((f"Restored After Rollback ({view})", _load_rgb_on_bg(res_p, tile_size)))
    tiles.append(("Pre vs Restored Diff (0-Change Proof)", _make_diff_overlay(pre_p, res_p, tile_size)))
    return _compose_panel(title, subtitle, tiles, out_path, tile_size=tile_size)


def _png_to_data_uri(path: Path) -> str:
    raw = path.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _outcome_badge_cls(val: str) -> str:
    v = val.lower()
    if v in ("fully_repaired", "pass", "unchanged", "completed", "suggest_only_complete"):
        return "ok"
    if v in ("improved_but_incomplete", "requires_human_review", "rolled_back"):
        return "warn"
    return "err"


def export_milestone4a1_reports(
    *,
    out_dir: Path,
    summary_data: dict[str, Any],
    panels: list[dict[str, Any]],
    export_fidelity_rows: list[dict[str, Any]] | None = None,
    post_edit_rollback_rows: list[dict[str, Any]] | None = None,
    report_stem: str = "milestone4a1_report",
) -> tuple[Path, Path]:
    """Export standalone HTML (base64-embedded PNGs) and Markdown Milestone 4A.1 reports."""
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / f"{report_stem}.md"
    html_path = out_dir / f"{report_stem}.html"

    lines = [
        "# Forge3D — Milestone 4A.1 Geometry Integrity, Export Fidelity & Repair Quality Report",
        "",
        f"**Overall Status**: `{summary_data.get('overall_status', 'unknown')}`  ",
        f"**Original Asset Integrity**: `{summary_data.get('all_originals_intact', False)}`  ",
        f"**AI-Only Autonomous Edits Authorized**: `{summary_data.get('ai_only_authorized_count', 0)}`  ",
        f"**Negative Control False Edits**: `{summary_data.get('negative_control_edits', 0)}`  ",
        "",
        "## Fixture Results Summary",
        "",
        "| Case | Category | Outcome | Status | Acc | Rej | Decl | RB | Orig SHA | Key Delta |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | :---: | --- |",
    ]
    for r in summary_data.get("cases", []):
        oc = r.get("outcome", r.get("status", ""))
        lines.append(
            f"| `{r['name']}` | {r['kind']} | `{oc}` | **{r['status']}** | "
            f"{r['accepted']} | {r['rejected']} | {r['declined']} | {r['rollbacks']} | "
            f"{'PASS' if r['orig_intact'] else 'FAIL'} | {r['delta_text']} |"
        )

    if export_fidelity_rows:
        lines.extend([
            "",
            "## Treasure Chest GLB Export Fidelity (Stage-by-Stage)",
            "",
            "| Stage | Bytes | Render V | Geom V | Faces | Degen | Dup V | Bd Edges | Loops | NM | Comps | Wt | Normals Attr |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |",
        ])
        for row in export_fidelity_rows:
            lines.append(
                f"| `{row['stage']}` | {row.get('bytes', 0):,} | {row.get('render_v', 0):,} | {row.get('geom_v', 0):,} | "
                f"{row.get('faces', 0):,} | {row.get('degen', 0)} | {row.get('dup_v', 0):,} | "
                f"{row.get('bd_e', 0):,} | {row.get('loops', 0):,} | {row.get('nm', 0)} | "
                f"{row.get('comps', 0)} | {row.get('wt', '')} | {row.get('normals_attr', '')} |"
            )

    if post_edit_rollback_rows:
        lines.extend([
            "",
            "## Actual Post-Edit Rollback Validation (Blender Tool Succeeded -> Evaluator Caught -> Restored)",
            "",
            "| Scenario | Tool Succeeded | Outcome | Rolled Back | Byte-Identical Restore | Triggered Check |",
            "| --- | :---: | --- | :---: | :---: | --- |",
        ])
        for rb in post_edit_rollback_rows:
            lines.append(
                f"| `{rb['scenario']}` | {'YES' if rb['tool_succeeded'] else 'NO'} | `{rb['outcome']}` | "
                f"{'YES' if rb['rolled_back'] else 'NO'} | {'YES' if rb['restored_byte_identical'] else 'NO'} | "
                f"{rb['reason']} |"
            )

    lines.extend(["", "## Visual Before/After Comparisons (Frozen Cameras)", ""])
    for p in panels:
        rel = Path(p["path"]).name
        lines.extend([
            f"### {p['title']}",
            "",
            f"{p.get('caption', '')}",
            "",
            f"![{p['title']}]({rel})",
            "",
        ])
    md_path.write_text("\n".join(lines), encoding="utf-8")

    # Standalone HTML report with base64-embedded PNGs
    rows_html = []
    for r in summary_data.get("cases", []):
        oc = str(r.get("outcome", r.get("status", "")))
        st_cls = "ok" if r["orig_intact"] and r["status"] in ("PASS", "completed", "suggest_only_complete") else "warn"
        oc_cls = _outcome_badge_cls(oc)
        rows_html.append(
            "<tr>"
            f"<td><code>{html.escape(r['name'])}</code></td>"
            f"<td>{html.escape(r['kind'])}</td>"
            f"<td><span class='badge {oc_cls}'>{html.escape(oc)}</span></td>"
            f"<td><span class='badge {st_cls}'>{html.escape(r['status'])}</span></td>"
            f"<td class='num'>{r['accepted']}</td>"
            f"<td class='num'>{r['rejected']}</td>"
            f"<td class='num'>{r['declined']}</td>"
            f"<td class='num'>{r['rollbacks']}</td>"
            f"<td>{'PASS' if r['orig_intact'] else 'FAIL'}</td>"
            f"<td>{html.escape(r['delta_text'])}</td>"
            "</tr>"
        )

    fid_section = ""
    if export_fidelity_rows:
        frows = []
        for row in export_fidelity_rows:
            frows.append(
                "<tr>"
                f"<td><code>{html.escape(str(row['stage']))}</code></td>"
                f"<td class='num'>{int(row.get('bytes', 0)):,}</td>"
                f"<td class='num'>{int(row.get('render_v', 0)):,}</td>"
                f"<td class='num'>{int(row.get('geom_v', 0)):,}</td>"
                f"<td class='num'>{int(row.get('faces', 0)):,}</td>"
                f"<td class='num'>{int(row.get('degen', 0))}</td>"
                f"<td class='num'>{int(row.get('dup_v', 0)):,}</td>"
                f"<td class='num'>{int(row.get('bd_e', 0)):,}</td>"
                f"<td class='num'>{int(row.get('loops', 0)):,}</td>"
                f"<td class='num'>{int(row.get('nm', 0))}</td>"
                f"<td class='num'>{int(row.get('comps', 0))}</td>"
                f"<td>{html.escape(str(row.get('wt', '')))}</td>"
                f"<td>{html.escape(str(row.get('normals_attr', '')))}</td>"
                "</tr>"
            )
        fid_section = (
            "<h2>Treasure Chest GLB Export Fidelity (Stage-by-Stage)</h2>"
            "<table><thead><tr>"
            "<th>Stage</th><th>Bytes</th><th>Render V</th><th>Geom V</th><th>Faces</th><th>Degen</th>"
            "<th>Dup V</th><th>Bd Edges</th><th>Loops</th><th>NM</th><th>Comps</th><th>Wt</th><th>Normals Attr</th>"
            "</tr></thead><tbody>" + "".join(frows) + "</tbody></table>"
        )

    rb_section = ""
    if post_edit_rollback_rows:
        rrows = []
        for rb in post_edit_rollback_rows:
            b_cls = "ok" if (rb["tool_succeeded"] and rb["rolled_back"] and rb["restored_byte_identical"]) else "err"
            rrows.append(
                "<tr>"
                f"<td><code>{html.escape(rb['scenario'])}</code></td>"
                f"<td>{'YES' if rb['tool_succeeded'] else 'NO'}</td>"
                f"<td><span class='badge {b_cls}'>{html.escape(rb['outcome'])}</span></td>"
                f"<td>{'YES' if rb['rolled_back'] else 'NO'}</td>"
                f"<td>{'YES' if rb['restored_byte_identical'] else 'NO'}</td>"
                f"<td>{html.escape(rb['reason'])}</td>"
                "</tr>"
            )
        rb_section = (
            "<h2>Actual Post-Edit Rollback Validation</h2>"
            "<table><thead><tr>"
            "<th>Scenario</th><th>Tool Succeeded</th><th>Outcome</th><th>Rolled Back</th><th>Byte-Identical</th><th>Triggered Check</th>"
            "</tr></thead><tbody>" + "".join(rrows) + "</tbody></table>"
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
<title>Forge3D Milestone 4A.1 Proof Report (Standalone)</title>
<style>
  body {{ font-family: -apple-system, Segoe UI, sans-serif; background:#15181d; color:#e5eaf0; margin:24px; }}
  h1 {{ margin-bottom:4px; }}
  h2 {{ margin-top:26px; font-size:18px; color:#dce6f5; }}
  .meta {{ color:#9aa7b8; margin-bottom:20px; }}
  table {{ width:100%; border-collapse:collapse; margin-bottom:22px; font-size:12.5px; }}
  th, td {{ border:1px solid #2b313c; padding:7px 9px; text-align:left; }}
  th {{ background:#1f242d; }}
  td.num {{ text-align:right; font-variant-numeric: tabular-nums; }}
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
  <h1>Forge3D — Milestone 4A.1 Hardening &amp; Export Fidelity Proof</h1>
  <div class="meta">
    Status: <b>{html.escape(str(summary_data.get('overall_status')))}</b> ·
    Originals Intact: <b>{summary_data.get('all_originals_intact')}</b> ·
    AI-Only Authorized: <b>{summary_data.get('ai_only_authorized_count', 0)}</b> ·
    Negative Control Edits: <b>{summary_data.get('negative_control_edits', 0)}</b> ·
    Total Wall: <b>{perf.get('total_wall_seconds', 0)}s</b> ·
    Embedded Standalone HTML
  </div>
  <h2>Fixture &amp; Generalization Results</h2>
  <table>
    <thead>
      <tr>
        <th>Case</th><th>Kind</th><th>Outcome</th><th>Status</th>
        <th>Acc</th><th>Rej</th><th>Decl</th><th>RB</th><th>Orig SHA</th><th>Key Delta</th>
      </tr>
    </thead>
    <tbody>
      {"".join(rows_html)}
    </tbody>
  </table>
  {fid_section}
  {rb_section}
  <h2>Visual Before/After Comparisons (Frozen Cameras)</h2>
  {"".join(panels_html)}
</body>
</html>
"""
    html_path.write_text(html_doc, encoding="utf-8")
    return html_path, md_path


def export_milestone4a_reports(
    *,
    out_dir: Path,
    summary_data: dict[str, Any],
    panels: list[dict[str, Any]],
) -> tuple[Path, Path]:
    """Export both HTML and Markdown Milestone 4A visual proof reports."""
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / "milestone4a_report.md"
    html_path = out_dir / "milestone4a_report.html"

    # Markdown report
    lines = [
        "# Forge3D — Milestone 4A Visual Proof & Validation Report",
        "",
        f"**Overall Status**: `{summary_data.get('overall_status', 'unknown')}`  ",
        f"**Original Asset Integrity**: `{summary_data.get('all_originals_intact', False)}`  ",
        f"**AI-Only Autonomous Edits Authorized**: `{summary_data.get('ai_only_authorized_count', 0)}`  ",
        f"**Negative Control False Edits**: `{summary_data.get('negative_control_edits', 0)}`  ",
        "",
        "## Fixture Results Summary",
        "",
        "| Case | Category | Mode | Status | Accepted | Rejected | Declined | Rollbacks | Orig SHA-256 | Key Delta |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | :---: | --- |",
    ]
    for r in summary_data.get("cases", []):
        lines.append(
            f"| `{r['name']}` | {r['kind']} | `{r['mode']}` | **{r['status']}** | "
            f"{r['accepted']} | {r['rejected']} | {r['declined']} | {r['rollbacks']} | "
            f"{'PASS' if r['orig_intact'] else 'FAIL'} | {r['delta_text']} |"
        )
    lines.extend(["", "## Visual Before/After Comparisons", ""])
    for p in panels:
        rel = Path(p["path"]).name
        lines.extend([
            f"### {p['title']}",
            "",
            f"{p.get('caption', '')}",
            "",
            f"![{p['title']}]({rel})",
            "",
        ])
    md_path.write_text("\n".join(lines), encoding="utf-8")

    # Self-contained HTML report with relative PNG links
    rows_html = []
    for r in summary_data.get("cases", []):
        badge_cls = "ok" if r["orig_intact"] and r["status"] in ("PASS", "completed", "suggest_only_complete") else "warn"
        rows_html.append(
            "<tr>"
            f"<td><code>{html.escape(r['name'])}</code></td>"
            f"<td>{html.escape(r['kind'])}</td>"
            f"<td><code>{html.escape(r['mode'])}</code></td>"
            f"<td><span class='badge {badge_cls}'>{html.escape(r['status'])}</span></td>"
            f"<td class='num'>{r['accepted']}</td>"
            f"<td class='num'>{r['rejected']}</td>"
            f"<td class='num'>{r['declined']}</td>"
            f"<td class='num'>{r['rollbacks']}</td>"
            f"<td>{'PASS' if r['orig_intact'] else 'FAIL'}</td>"
            f"<td>{html.escape(r['delta_text'])}</td>"
            "</tr>"
        )
    panels_html = []
    for p in panels:
        rel = Path(p["path"]).name
        panels_html.append(
            "<section class='card'>"
            f"<h3>{html.escape(p['title'])}</h3>"
            f"<p class='cap'>{html.escape(p.get('caption', ''))}</p>"
            f"<img src='{html.escape(rel)}' alt='{html.escape(p['title'])}' />"
            "</section>"
        )
    perf = summary_data.get("performance", {})
    html_doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Forge3D Milestone 4A Proof Report</title>
<style>
  body {{ font-family: -apple-system, Segoe UI, sans-serif; background:#15181d; color:#e5eaf0; margin:24px; }}
  h1 {{ margin-bottom:4px; }}
  .meta {{ color:#9aa7b8; margin-bottom:20px; }}
  table {{ width:100%; border-collapse:collapse; margin-bottom:24px; font-size:13px; }}
  th, td {{ border:1px solid #2b313c; padding:8px 10px; text-align:left; }}
  th {{ background:#1f242d; }}
  td.num {{ text-align:right; }}
  .badge {{ padding:2px 8px; border-radius:4px; font-weight:600; font-size:12px; }}
  .badge.ok {{ background:#1f4d35; color:#9af0be; }}
  .badge.warn {{ background:#5c3a1a; color:#ffd09a; }}
  .card {{ background:#1c2027; border:1px solid #2b313c; border-radius:8px; padding:14px; margin-bottom:18px; }}
  .card img {{ max-width:100%; border-radius:4px; }}
  .cap {{ color:#a9b6c7; font-size:13px; margin-top:4px; }}
  code {{ background:#232833; padding:1px 5px; border-radius:3px; }}
</style>
</head>
<body>
  <h1>Forge3D — Milestone 4A Transactional Refinement Proof</h1>
  <div class="meta">
    Status: <b>{html.escape(str(summary_data.get('overall_status')))}</b> ·
    Originals Intact: <b>{summary_data.get('all_originals_intact')}</b> ·
    AI-Only Authorized: <b>{summary_data.get('ai_only_authorized_count', 0)}</b> ·
    Negative Control Edits: <b>{summary_data.get('negative_control_edits', 0)}</b> ·
    Total Wall: <b>{perf.get('total_wall_seconds', 0)}s</b>
  </div>
  <table>
    <thead>
      <tr>
        <th>Case</th><th>Kind</th><th>Mode</th><th>Status</th>
        <th>Acc</th><th>Rej</th><th>Decl</th><th>Rollbacks</th><th>Orig SHA</th><th>Key Delta</th>
      </tr>
    </thead>
    <tbody>
      {"".join(rows_html)}
    </tbody>
  </table>
  {"".join(panels_html)}
</body>
</html>
"""
    html_path.write_text(html_doc, encoding="utf-8")
    return html_path, md_path
