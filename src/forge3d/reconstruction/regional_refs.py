"""Regional reference cropping — dedicated high-res crops of a region from canonical reference views.

Phase 4.5 feeds independent Hunyuan3D generation with *regional* references instead of the whole
asset: for each :class:`~forge3d.inspection.schemas.AssetRegion`, every canonical view that carries a
2D bbox is cropped around that bbox (with padding), giving the generator an isolated look at just the
head/hand/boot/equipment. Explicit ``RegionalReferenceItem`` entries on the region win over automatic
crops when present (dedicated artist-supplied refs beat derived crops).
"""

from __future__ import annotations

import logging
from pathlib import Path

import cv2

from forge3d.inspection.schemas import AssetRegion
from forge3d.project.manager import ProjectManager

logger = logging.getLogger(__name__)

# Canonical views that map 1:1 onto backend view keys (front=-Y, back=+Y, left=+X, right=-X)
REGIONAL_VIEWS = ("front", "back", "left", "right")


def _resolve_reference_path(project: ProjectManager, slot_value: str) -> Path | None:
    for ref in project.metadata.references:
        if ref.slot.value != slot_value:
            continue
        processed = project.root_dir / ref.processed_rel_path
        if processed.exists():
            return processed
        original = project.root_dir / ref.original_rel_path
        if original.exists():
            return original
    return None


def crop_region_from_image(image_path: Path, bbox_norm: list[float], output_path: Path, margin_ratio: float = 0.35) -> Path | None:
    """Crop ``bbox_norm`` [x0, y0, x1, y1] (normalized) from an image with proportional padding."""
    img = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    h, w = img.shape[:2]
    x0, y0, x1, y1 = bbox_norm
    bx0, by0, bx1, by1 = int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)
    pad_x = max(1, int((bx1 - bx0) * margin_ratio))
    pad_y = max(1, int((by1 - by0) * margin_ratio))
    bx0 = max(0, bx0 - pad_x)
    by0 = max(0, by0 - pad_y)
    bx1 = min(w, bx1 + pad_x)
    by1 = min(h, by1 + pad_y)
    if bx1 <= bx0 or by1 <= by0:
        return None
    crop = img[by0:by1, bx0:bx1]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), crop)
    return output_path


def crop_regional_references(
    project: ProjectManager,
    region: AssetRegion,
    output_dir: Path,
    margin_ratio: float = 0.35,
) -> dict[str, str]:
    """Produce dedicated regional references for one region; returns ``{view_key: path}``.

    Priority order per view: explicit ``RegionalReferenceItem`` images (label-matched to the view when
    possible), then automatic bbox crops from the canonical reference of that view. Views with neither
    are simply omitted — a single-view crop still routes generation in ``multiview`` mode.
    """
    crops: dict[str, str] = {}

    # 1. Dedicated regional references (artist-supplied) — mapped by label hints when present
    for item in region.regional_references:
        src = Path(item.image_path)
        if not src.exists():
            continue
        hint = item.label.lower()
        target_view = next((v for v in REGIONAL_VIEWS if v in hint), None)
        if target_view and target_view not in crops:
            dest = output_dir / f"{region.region_id}_{target_view}{src.suffix}"
            dest.parent.mkdir(parents=True, exist_ok=True)
            import shutil

            shutil.copy2(src, dest)
            crops[target_view] = str(dest)

    # 2. Automatic bbox crops from canonical views
    for view in REGIONAL_VIEWS:
        if view in crops:
            continue
        bbox = region.bboxes_2d.get(view)
        if not bbox or len(bbox) != 4:
            continue
        ref_path = _resolve_reference_path(project, view)
        if ref_path is None:
            continue
        dest = output_dir / f"{region.region_id}_{view}.crop.png"
        cropped = crop_region_from_image(ref_path, bbox, dest, margin_ratio=margin_ratio)
        if cropped is not None:
            crops[view] = str(cropped)

    # 3. Closeup renders as a last resort (already high-res regional imagery)
    if not crops and region.closeup_render_paths:
        for view, path in region.closeup_render_paths.items():
            p = Path(path)
            if p.exists() and len(crops) < len(REGIONAL_VIEWS):
                dest = output_dir / f"{region.region_id}_{view}_closeup{p.suffix}"
                dest.parent.mkdir(parents=True, exist_ok=True)
                import shutil

                shutil.copy2(p, dest)
                crops[view] = str(dest)

    if not crops:
        logger.warning("Region %s (%s) had no croppable views", region.region_id, region.label)
    return crops