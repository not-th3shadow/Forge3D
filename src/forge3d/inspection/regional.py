"""Regional reference attachment (with provenance tracking) and high-res close-up rendering."""

from __future__ import annotations

import shutil
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from forge3d.core.models import AssetCategory
from forge3d.inspection.renderer import InspectionRenderResult, render_region_closeup_for_mesh
from forge3d.inspection.schemas import (
    AssetRegion,
    ReferenceComparisonSummary,
    ReferenceProvenance,
    RegionalReferenceItem,
)


def attach_regional_reference(
    region: AssetRegion,
    source_image_path: str | Path,
    provenance: ReferenceProvenance,
    storage_dir: str | Path,
    label: str = "",
    notes: str = "",
) -> RegionalReferenceItem:
    """Copy a regional reference image at full original resolution with explicit provenance metadata."""
    src = Path(source_image_path).resolve()
    if not src.exists():
        raise FileNotFoundError(f"Regional reference image not found: {src}")

    dst_dir = Path(storage_dir) / region.region_id
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / src.name
    if dst.resolve() != src:
        shutil.copy2(src, dst)

    with Image.open(dst) as im:
        w, h = im.size

    item = RegionalReferenceItem(
        region_id=region.region_id,
        image_path=str(dst),
        provenance=provenance,
        label=label or src.stem,
        original_width=int(w),
        original_height=int(h),
        notes=notes,
    )
    region.regional_references.append(item)
    return item


def crop_reference_for_region(
    region: AssetRegion,
    full_reference_path: str | Path,
    bbox_2d_norm: list[float],
    storage_dir: str | Path,
    label: str = "",
) -> RegionalReferenceItem:
    """Create a cropped inspection copy labeled honestly as CROPPED_ORIGINAL_REFERENCE."""
    src = Path(full_reference_path).resolve()
    with Image.open(src) as im:
        w, h = im.size
        x0 = max(0, min(w - 1, int(round(bbox_2d_norm[0] * w))))
        y0 = max(0, min(h - 1, int(round(bbox_2d_norm[1] * h))))
        x1 = max(x0 + 1, min(w, int(round(bbox_2d_norm[2] * w))))
        y1 = max(y0 + 1, min(h, int(round(bbox_2d_norm[3] * h))))
        crop = im.crop((x0, y0, x1, y1))

        dst_dir = Path(storage_dir) / region.region_id
        dst_dir.mkdir(parents=True, exist_ok=True)
        out_path = dst_dir / f"crop_{region.region_id}_{src.stem}.png"
        crop.save(out_path, format="PNG")
        cw, ch = crop.size

    item = RegionalReferenceItem(
        region_id=region.region_id,
        image_path=str(out_path),
        provenance=ReferenceProvenance.CROPPED_ORIGINAL_REFERENCE,
        label=label or f"Crop of {src.name}",
        original_width=int(cw),
        original_height=int(ch),
        notes="Cropped from full-object reference — does NOT contain additional native resolution detail.",
    )
    region.regional_references.append(item)
    return item


def render_closeup_for_region(
    region: AssetRegion,
    mesh_path: str | Path,
    blender_executable: str,
    cache_root: str | Path,
    views: list[str] | None = None,
    resolution: int = 1024,
    margin: float = 1.35,
    cancel_event: threading.Event | None = None,
) -> dict[str, str]:
    """Render tight high-resolution close-up views for a region using its 3D Blender bounds."""
    if not region.bounds_3d_blender or len(region.bounds_3d_blender) != 2:
        raise ValueError(f"Region '{region.label}' does not have valid 3D Blender bounds yet.")
    bmin, bmax = region.bounds_3d_blender
    res = render_region_closeup_for_mesh(
        mesh_path=mesh_path,
        blender_executable=blender_executable,
        cache_root=cache_root,
        region_id=region.region_id,
        bbox_min_blender=bmin,
        bbox_max_blender=bmax,
        views=views or ["front", "front_left_3q", "front_right_3q"],
        passes=["clay", "depth", "normal"],
        resolution=resolution,
        margin=margin,
        cancel_event=cancel_event,
    )
    saved: dict[str, str] = {}
    for v, pmap in res.files.items():
        if "clay" in pmap:
            saved[v] = pmap["clay"]
            region.closeup_render_paths[v] = pmap["clay"]
    return saved


@dataclass
class RegionalCropSpec:
    """One paired reference + clay regional crop for focused high-resolution VLM inspection."""

    region_label: str
    view_name: str
    crop_bbox_norm_render: list[float]  # [x0, y0, x1, y1] in full render view [0, 1]
    crop_bbox_norm_ref: list[float]     # [x0, y0, x1, y1] in full reference image [0, 1]
    clay_crop_path: Path
    ref_crop_path: Path | None = None
    paired_group: str = ""
    rationale: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


def _foreground_bbox_norm(img_path: Path, alpha_thresh: int = 16) -> tuple[float, float, float, float]:
    """Return tight normalized [x0, y0, x1, y1] bounds of the non-background foreground."""
    with Image.open(img_path) as im:
        w, h = im.size
        rgba = np.asarray(im.convert("RGBA"))
        alpha = rgba[..., 3]
        if int((alpha > alpha_thresh).sum()) > 50 and int((alpha <= alpha_thresh).sum()) > 50:
            mask = alpha > alpha_thresh
        else:
            # Non-transparent fallback: distance from corner background color
            rgb = rgba[..., :3].astype(np.float32)
            bg = np.median(np.stack([rgb[0, 0], rgb[0, -1], rgb[-1, 0], rgb[-1, -1]], axis=0), axis=0)
            mask = np.linalg.norm(rgb - bg[None, None, :], axis=-1) > 12.0
        ys, xs = np.nonzero(mask)
        if len(xs) < 20:
            return (0.05, 0.05, 0.95, 0.95)
        x0 = max(0.0, float(xs.min()) / max(w - 1, 1))
        y0 = max(0.0, float(ys.min()) / max(h - 1, 1))
        x1 = min(1.0, float(xs.max()) / max(w - 1, 1))
        y1 = min(1.0, float(ys.max()) / max(h - 1, 1))
        return (x0, y0, x1, y1)


def _sub_bbox(fg: tuple[float, float, float, float], fx0: float, fy0: float, fx1: float, fy1: float, pad: float = 0.025) -> list[float]:
    gx0, gy0, gx1, gy1 = fg
    fw = max(gx1 - gx0, 1e-4)
    fh = max(gy1 - gy0, 1e-4)
    x0 = max(0.0, gx0 + fw * fx0 - pad)
    y0 = max(0.0, gy0 + fh * fy0 - pad)
    x1 = min(1.0, gx0 + fw * fx1 + pad)
    y1 = min(1.0, gy0 + fh * fy1 + pad)
    return [round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4)]


def _save_crop(src: Path, bbox_norm: list[float], out_path: Path, bg_rgb: tuple[int, int, int] = (128, 128, 128)) -> Path:
    """Save an opaque mid-gray-composited PNG crop without modifying the source image."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as im:
        has_alpha = im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info)
        if has_alpha:
            rgba = im.convert("RGBA")
            canvas = Image.new("RGBA", rgba.size, (*bg_rgb, 255))
            rgb = Image.alpha_composite(canvas, rgba).convert("RGB")
        else:
            rgb = im.convert("RGB")
        w, h = rgb.size
        x0 = max(0, min(w - 1, int(round(bbox_norm[0] * w))))
        y0 = max(0, min(h - 1, int(round(bbox_norm[1] * h))))
        x1 = max(x0 + 2, min(w, int(round(bbox_norm[2] * w))))
        y1 = max(y0 + 2, min(h, int(round(bbox_norm[3] * h))))
        crop = rgb.crop((x0, y0, x1, y1))
        crop.save(out_path, format="PNG")
    return out_path


def propose_regional_inspection_crops(
    *,
    category: AssetCategory,
    reference_paths: dict[str, Path],
    render_result: InspectionRenderResult,
    output_dir: Path,
    comparison: ReferenceComparisonSummary | None = None,
) -> list[RegionalCropSpec]:
    """Propose generalizable category- and silhouette-driven high-resolution regional crops.

    Zero benchmark-specific hardcoding: regions are derived strictly from AssetCategory,
    orthographic foreground silhouette proportions, and optional quantitative IoU signals.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    specs: list[RegionalCropSpec] = []

    def _add_crop(label: str, view: str, fx0: float, fy0: float, fx1: float, fy1: float, rationale: str, paired_group: str = "", pad: float = 0.025) -> None:
        clay_p = render_result.get_pass(view, "clay")
        if clay_p is None or not clay_p.exists():
            return
        ref_p = reference_paths.get(view)
        if ref_p is not None and not ref_p.exists():
            ref_p = None
        ren_fg = _foreground_bbox_norm(clay_p)
        ren_box = _sub_bbox(ren_fg, fx0, fy0, fx1, fy1, pad=pad)
        safe = "".join(ch if ch.isalnum() else "_" for ch in f"{view}_{label}".lower()).strip("_")
        clay_crop = _save_crop(clay_p, ren_box, output_dir / f"{safe}_clay.png")
        ref_crop: Path | None = None
        ref_box = list(ren_box)
        if ref_p is not None:
            # Map same relative foreground sub-box onto the reference's tight fg bounds (isotropic, zero warping)
            ref_fg = _foreground_bbox_norm(ref_p)
            ref_box = _sub_bbox(ref_fg, fx0, fy0, fx1, fy1, pad=pad)
            ref_crop = _save_crop(ref_p, ref_box, output_dir / f"{safe}_ref.png")
        specs.append(
            RegionalCropSpec(
                region_label=label,
                view_name=view,
                crop_bbox_norm_render=ren_box,
                crop_bbox_norm_ref=ref_box,
                clay_crop_path=clay_crop,
                ref_crop_path=ref_crop,
                paired_group=paired_group,
                rationale=rationale,
            )
        )

    front_clay = render_result.get_pass("front", "clay")
    fg_aspect = 1.0
    if front_clay and front_clay.exists():
        gx0, gy0, gx1, gy1 = _foreground_bbox_norm(front_clay)
        fg_aspect = (gy1 - gy0) / max(gx1 - gx0, 1e-4)

    covered_views: set[str] = set()
    if category == AssetCategory.CHARACTER:
        covered_views.add("front")
        if fg_aspect > 1.35:
            # Full-body character silhouette heuristic
            _add_crop(
                "Upper Head & Face",
                "front",
                0.24, 0.0, 0.76, 0.24,
                "Full-body front silhouette height/width > 1.35; close-up isolates facial features and hair.",
                pad=0.02,
            )
            _add_crop(
                "Hands, Waist & Mid-Body Accessories",
                "front",
                0.0, 0.36, 1.0, 0.64,
                "Full-body mid-band isolates fingers/hands and belt/equipment placement at high resolution.",
                pad=0.02,
            )
            _add_crop(
                "Lower Limbs & Footwear",
                "front",
                0.0, 0.72, 1.0, 1.0,
                "Full-body lower band isolates boots/feet and silhouette grounding.",
                pad=0.02,
            )
        else:
            # Bust / head close-up silhouette heuristic
            _add_crop(
                "Upper Hair, Brow & Eyes",
                "front",
                0.0, 0.0, 1.0, 0.58,
                "Compact character silhouette; upper crop inspects hair flow, brow ridge, and eye/eyelid geometry.",
                pad=0.02,
            )
            _add_crop(
                "Mid & Lower Face (Eyes, Nose, Mouth, Jaw)",
                "front",
                0.09, 0.30, 0.91, 0.90,
                "Compact character silhouette; lower facial crop inspects eyes, nostrils, lips, and beard/jaw relief.",
                pad=0.02,
            )
    elif category == AssetCategory.ORGANIC:
        covered_views.add("front")
        _add_crop(
            "Head, Face & Upper Appendages",
            "front",
            0.0, 0.0, 1.0, 0.38,
            "Organic upper band isolates facial anatomy, eyes, mouth, and horns/crests.",
            pad=0.02,
        )
        _add_crop(
            "Torso & Surface Detail",
            "front",
            0.15, 0.28, 0.85, 0.74,
            "Central organic body crop inspects surface relief, scale/skin detail, and straps/armor.",
            pad=0.02,
        )
        _add_crop(
            "Extremities & Claws",
            "front",
            0.0, 0.46, 1.0, 1.0,
            "Lower organic band isolates hands/claws, feet, and tail grounding.",
            pad=0.02,
        )
    else:
        # PROP / PRECISION: inspect front hardware, paired anatomical sides, and rear structure
        _add_crop(
            "Front Hardware & Surface Detail",
            "front",
            0.08, 0.08, 0.92, 0.92,
            "Central front crop inspects locks, seams, panel gaps, rivets, and relief boundaries.",
            pad=0.02,
        )
        covered_views.add("front")
        if render_result.get_pass("left", "clay") and render_result.get_pass("right", "clay"):
            _add_crop(
                "Anatomical Left Side",
                "left",
                0.0, 0.0, 1.0, 1.0,
                "Paired side inspection (left) checks hardware, seams, and asymmetric features.",
                paired_group="left_vs_right_sides",
                pad=0.025,
            )
            _add_crop(
                "Anatomical Right Side",
                "right",
                0.0, 0.0, 1.0, 1.0,
                "Paired side inspection (right) checks symmetry vs intentional asymmetry and duplicated elements.",
                paired_group="left_vs_right_sides",
                pad=0.025,
            )
            covered_views.update({"left", "right"})
        if render_result.get_pass("back", "clay") and reference_paths.get("back"):
            _add_crop(
                "Rear Hardware & Structure",
                "back",
                0.05, 0.05, 0.95, 0.95,
                "Rear crop inspects hinges, fasteners, back seams, and mounting hardware.",
                pad=0.025,
            )
            covered_views.add("back")

    # Optional quantitative comparison-driven extra crop for any uncovered low-IoU view
    if comparison is not None and comparison.views:
        worst = min(comparison.views, key=lambda v: v.silhouette_iou)
        if worst.view not in covered_views and worst.silhouette_iou < 0.88:
            _add_crop(
                f"Low-IoU Region ({worst.view})",
                worst.view,
                0.0, 0.0, 1.0, 1.0,
                f"Quantitative silhouette IoU on '{worst.view}' was {worst.silhouette_iou:.3f} (< 0.88).",
                pad=0.025,
            )

    return specs
