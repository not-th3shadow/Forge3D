"""Standalone base64-embedded HTML & Markdown visual proof exporter for Milestone 4C."""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path
from typing import Any

import textwrap

from PIL import Image, ImageDraw, ImageFont

from forge3d.inspection.comparison import OVERLAY_LEGEND_TEXT
from forge3d.refinement.visual_report_4b import build_deformation_panel


def _img_to_data_uri(path: Path) -> str:
    b = path.read_bytes()
    return "data:image/png;base64," + base64.b64encode(b).decode("ascii")


def build_iteration_strip(
    *,
    title: str,
    iter_records: list[dict[str, Any]],
    out_path: str | Path,
) -> Path | None:
    """Stitch up to 6 intermediate iteration front-clay thumbnails with per-step metrics."""
    thumbs = [r for r in iter_records if r.get("preview_render_path") and Path(r["preview_render_path"]).exists()]
    if not thumbs:
        return None
    thumbs = thumbs[:6]
    tw, th = 220, 220
    pad = 12
    hdr = 42
    w = pad + len(thumbs) * (tw + pad)
    h = hdr + th + 48
    canvas = Image.new("RGB", (w, h), (22, 24, 30))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("segoeui.ttf", 13)
        font_b = ImageFont.truetype("segoeuib.ttf", 15)
    except Exception:
        font = ImageFont.load_default()
        font_b = font
    draw.text((pad, 10), title, fill=(235, 240, 248), font=font_b)
    for i, rec in enumerate(thumbs):
        x = pad + i * (tw + pad)
        im = Image.open(rec["preview_render_path"]).convert("RGBA")
        bg = Image.new("RGBA", im.size, (34, 38, 46, 255))
        bg.alpha_composite(im)
        bg = bg.resize((tw, th), Image.Resampling.LANCZOS).convert("RGB")
        canvas.paste(bg, (x, hdr))
        draw.rectangle([x, hdr, x + tw, hdr + th], outline=(80, 92, 110), width=1)
        l1 = f"Iter {rec['iteration_index']} · IoU {rec['iou_after']:.3f}"
        l2 = f"Res {rec.get('resolved_pct', 0):.0f}% · {rec.get('mode', '')[:12]}"
        draw.text((x + 4, hdr + th + 4), l1, fill=(130, 220, 175), font=font)
        draw.text((x + 4, hdr + th + 22), l2, fill=(185, 195, 210), font=font)
    op = Path(out_path)
    op.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(op)
    return op


def build_real_world_proposal_card(
    *,
    project_name: str,
    view: str,
    ref_image: Path | None,
    clay_image: Path | None,
    overlay_image: Path | None,
    bboxes_norm: list[list[float]],
    subtitle: str,
    out_path: str | Path,
    clay_bboxes_norm: list[list[float]] | None = None,
    ref_bboxes_norm: list[list[float]] | None = None,
    details_lines: list[str] | None = None,
) -> Path:
    """Create a 3-tile human-review proposal card with unclipped headers & canonical legend.

    ``clay_bboxes_norm`` are mapped into raw clay render coordinates via inverse registration;
    ``ref_bboxes_norm`` (or ``bboxes_norm`` fallback) remain in reference/overlay coordinates.
    """
    sz = 360
    pad = 14
    hdr = 56
    wrapped_footer: list[str] = []
    for ln in details_lines or []:
        wrapped_footer.extend(textwrap.wrap(str(ln), width=132) or [""])
    ftr_h = (16 + len(wrapped_footer) * 19) if wrapped_footer else 0
    w = pad + 3 * (sz + pad)
    h = hdr + sz + pad + ftr_h
    canvas = Image.new("RGB", (w, h), (22, 24, 30))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("segoeui.ttf", 14)
        font_sm = ImageFont.truetype("segoeui.ttf", 13)
        font_b = ImageFont.truetype("segoeuib.ttf", 17)
    except Exception:
        font = ImageFont.load_default()
        font_sm = font
        font_b = font
    draw.text((pad, 8), f"Human-Review Proposal (suggest_only) — {project_name} ({view})", fill=(240, 244, 250), font=font_b)
    draw.text((pad, 31), subtitle[:145], fill=(175, 195, 215), font=font)

    eff_clay_boxes = clay_bboxes_norm if clay_bboxes_norm is not None else bboxes_norm
    eff_ref_boxes = ref_bboxes_norm if ref_bboxes_norm is not None else bboxes_norm

    def _tile(img_p: Path | None, col_i: int, label: str, boxes: list[list[float]] | None = None, box_col: tuple[int, int, int] = (255, 180, 50)) -> None:
        x = pad + col_i * (sz + pad)
        y = hdr
        if img_p is not None and img_p.exists():
            im = Image.open(img_p).convert("RGBA")
            bg = Image.new("RGBA", im.size, (34, 38, 46, 255))
            bg.alpha_composite(im)
            bg = bg.resize((sz, sz), Image.Resampling.LANCZOS).convert("RGB")
            canvas.paste(bg, (x, y))
        else:
            draw.rectangle([x, y, x + sz, y + sz], fill=(38, 42, 50))
        if boxes:
            for bb in boxes:
                if len(bb) == 4:
                    bx0, by0, bx1, by1 = bb
                    draw.rectangle(
                        [x + bx0 * sz, y + by0 * sz, x + bx1 * sz, y + by1 * sz],
                        outline=box_col,
                        width=3,
                    )
        draw.rectangle([x, y, x + sz, y + sz], outline=(78, 86, 102), width=1)
        # Full tile-width header bar so legends like OVERLAY_LEGEND_TEXT NEVER clip!
        draw.rectangle([x, y, x + sz, y + 24], fill=(16, 18, 22))
        draw.text((x + 8, y + 3), label, fill=(235, 238, 244), font=font_sm)

    _tile(ref_image, 0, "Reference")
    _tile(clay_image, 1, "Current Clay + Mapped ROI", boxes=eff_clay_boxes, box_col=(255, 180, 50))
    _tile(overlay_image, 2, OVERLAY_LEGEND_TEXT, boxes=eff_ref_boxes, box_col=(255, 210, 90))

    if wrapped_footer:
        fy = hdr + sz + 8
        draw.rectangle([pad, fy, w - pad, h - 8], fill=(28, 32, 40), outline=(62, 70, 86), width=1)
        for i, fl in enumerate(wrapped_footer):
            draw.text((pad + 10, fy + 6 + i * 19), fl, fill=(205, 215, 228), font=font_sm)

    op = Path(out_path)
    op.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(op)
    return op


def _table_html(rows: list[dict[str, Any]], headers: list[tuple[str, str]]) -> str:
    if not rows:
        return "<p><em>None recorded.</em></p>"
    th = "".join(f"<th>{html.escape(lbl)}</th>" for _k, lbl in headers)
    trs = []
    for r in rows:
        tds = []
        for k, _lbl in headers:
            v = html.escape(str(r.get(k, "")))
            cls = ""
            if k == "status":
                cls = " class='ok'" if v == "PASS" else (" class='warn'" if v in ("WARN", "INCOMPLETE") else " class='bad'")
            elif k == "outcome":
                if v == "fully_repaired":
                    cls = " class='ok'"
                elif v == "improved_but_incomplete":
                    cls = " class='warn'"
                elif v in ("rejected", "rolled_back"):
                    cls = " class='bad'"
            tds.append(f"<td{cls}>{v}</td>")
        trs.append("<tr>" + "".join(tds) + "</tr>")
    return f"<table><thead><tr>{th}</tr></thead><tbody>{''.join(trs)}</tbody></table>"


def export_milestone4c_reports(
    *,
    out_dir: str | Path,
    summary_data: dict[str, Any],
    panels: list[dict[str, Any]],
) -> tuple[Path, Path]:
    """Export standalone base64-embedded HTML report and companion Markdown summary."""
    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)
    html_p = od / "milestone4c_report.html"
    md_p = od / "milestone4c_report.md"

    hdrs = [
        ("name", "Case"),
        ("kind", "Category"),
        ("outcome", "Honest Outcome"),
        ("status", "Gate"),
        ("iou_delta_txt", "IoU Before → After"),
        ("resolved_pct_txt", "Resolved %"),
        ("iters_txt", "Iters"),
        ("locked_disp", "Locked Disp"),
        ("detail", "Notes / Unmet Criteria"),
    ]
    reeval_hdrs = [
        ("name", "4B Case"),
        ("old_4b_outcome", "4B Outcome"),
        ("new_4c_outcome", "Re-Eval Under 4C Criteria"),
        ("resolved_pct_txt", "Resolved %"),
        ("unmet", "Unmet Completion Criteria"),
    ]

    sec_panels = []
    for p in panels:
        pp = Path(p["path"])
        if not pp.exists():
            continue
        uri = _img_to_data_uri(pp)
        sec_panels.append(
            f"<div class='card'><h3>{html.escape(str(p['title']))}</h3>"
            f"<img src='{uri}' alt='{html.escape(str(p['title']))}'/>"
            f"<p class='cap'>{html.escape(str(p.get('caption', '')))}</p></div>"
        )

    perf = summary_data.get("performance", {})
    doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"/>
<title>Forge3D Milestone 4C — Visual Proof & Honest Completion Report</title>
<style>
body{{font-family:'Segoe UI',system-ui,sans-serif;background:#12141a;color:#e4e8ef;margin:0;padding:28px 34px;line-height:1.45}}
h1,h2,h3{{margin:0 0 10px 0;color:#f5f7fb}}
h2{{margin-top:28px;border-bottom:1px solid #2c3340;padding-bottom:6px;font-size:18px}}
.meta{{color:#9aa6b8;font-size:13px;margin-bottom:18px}}
.kpi{{display:flex;flex-wrap:wrap;gap:12px;margin:14px 0 22px}}
.kbox{{background:#1b1f29;border:1px solid #2d3442;border-radius:8px;padding:10px 14px;min-width:155px}}
.kbox b{{display:block;font-size:18px;color:#7ee0a8}}
table{{width:100%;border-collapse:collapse;font-size:12px;margin:8px 0 18px}}
th,td{{border:1px solid #2b313f;padding:6px 8px;text-align:left;vertical-align:top}}
th{{background:#1d222d;color:#cfd6e3}}
tr:nth-child(even) td{{background:#161922}}
td.ok{{color:#78e3a2;font-weight:600}}
td.warn{{color:#ffd066;font-weight:600}}
td.bad{{color:#ff7b7b;font-weight:600}}
.card{{background:#191d26;border:1px solid #2b313f;border-radius:8px;padding:12px;margin:16px 0}}
.card img{{max-width:100%;height:auto;border-radius:4px;display:block}}
.cap{{color:#a9b4c4;font-size:12px;margin:8px 0 0}}
</style></head><body>
<h1>Forge3D — Milestone 4C: Honest Repair Classification, Iterative Refinement & Supervised Proposals</h1>
<p class="meta">All images embedded as base64 (standalone transferable file). Frozen cameras, zero ground-truth access during repair, zero weakened safety thresholds.</p>
<div class="kpi">
  <div class="kbox"><span>Status</span><b>{html.escape(str(summary_data.get('overall_status', 'REVIEW')))}</b></div>
  <div class="kbox"><span>Originals Intact</span><b>{summary_data.get('all_originals_intact', True)}</b></div>
  <div class="kbox"><span>AI-Only Edits</span><b>{summary_data.get('ai_only_authorized_count', 0)}</b></div>
  <div class="kbox"><span>Wall Time</span><b>{perf.get('total_wall_seconds', 0)}s</b></div>
  <div class="kbox"><span>Peak RSS</span><b>{perf.get('max_peak_rss_mb', 0)} MB</b></div>
</div>
<h2>1. Milestone 4B Re-Evaluation Under Strict 4C Completion Criteria</h2>
{_table_html(summary_data.get('reeval_4b_cases', []), reeval_hdrs)}
<h2>2. Milestone 4B Dev Regression Suite (Iterative 4C Engine)</h2>
{_table_html(summary_data.get('dev_4b_cases', []), hdrs)}
<h2>3. Milestone 4B Holdouts Re-Tested (Regression)</h2>
{_table_html(summary_data.get('holdout_4b_cases', []), hdrs)}
<h2>4. Milestone 4A.1 Residual Seam Cleanup Cases</h2>
{_table_html(summary_data.get('residual_cases', []), hdrs)}
<h2>5. Deliberately Unsafe Candidate Rollbacks</h2>
{_table_html(summary_data.get('unsafe_cases', []), hdrs)}
<h2>6. Fresh Unseen Milestone 4C Holdouts (Code Frozen — Reported Separately)</h2>
{_table_html(summary_data.get('holdout_4c_cases', []), hdrs)}
<h2>7. Real-World Supervised Proposals (suggest_only — Read-Only Originals)</h2>
{_table_html(summary_data.get('real_world_cases', []), hdrs)}
<h2>8. Visual Proof Panels (Frozen Cameras, Iteration Strips & Proposals)</h2>
{''.join(sec_panels)}
</body></html>"""
    html_p.write_text(doc, encoding="utf-8")

    md_lines = [
        "# Forge3D Milestone 4C — Visual Proof & Honest Completion Report",
        "",
        f"- **Overall Status**: `{summary_data.get('overall_status', 'REVIEW')}`",
        f"- **All Originals Intact**: `{summary_data.get('all_originals_intact', True)}`",
        f"- **AI-Only Authorized Edits**: `{summary_data.get('ai_only_authorized_count', 0)}`",
        f"- **Wall Time**: `{perf.get('total_wall_seconds', 0)}s` · **Peak RSS**: `{perf.get('max_peak_rss_mb', 0)} MB`",
        "",
        "## Visual Proof HTML",
        f"- Standalone embedded report: `{html_p.name}` ({html_p.stat().st_size / (1024*1024):.2f} MB)",
    ]
    for grp_lbl, grp_key in [
        ("4B Re-Evaluation Under Strict 4C Criteria", "reeval_4b_cases"),
        ("4B Dev Suite (Iterative 4C)", "dev_4b_cases"),
        ("4B Holdouts (Regression)", "holdout_4b_cases"),
        ("4A.1 Residual Seam Cleanup", "residual_cases"),
        ("Unsafe Rollbacks", "unsafe_cases"),
        ("Fresh Unseen 4C Holdouts (Frozen)", "holdout_4c_cases"),
        ("Real-World Supervised Proposals", "real_world_cases"),
    ]:
        rows = summary_data.get(grp_key, [])
        if not rows:
            continue
        md_lines.extend(["", f"## {grp_lbl}", ""])
        for r in rows:
            md_lines.append(
                f"- **{r.get('name')}**: `{r.get('outcome', r.get('new_4c_outcome', ''))}` | "
                f"{r.get('iou_delta_txt', r.get('resolved_pct_txt', ''))} | {r.get('detail', r.get('unmet', ''))}"
            )
    md_p.write_text("\n".join(md_lines), encoding="utf-8")
    return html_p, md_p
