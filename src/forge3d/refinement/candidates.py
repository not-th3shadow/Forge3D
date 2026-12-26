"""Bounded multi-candidate parameter generator for Milestone 4B deformation operations."""

from __future__ import annotations

from typing import Any

from forge3d.refinement.schemas import SilhouetteCorrectionPlan


def generate_deformation_candidates(
    plan: SilhouetteCorrectionPlan,
    *,
    max_candidates: int = 3,
    max_displacement_norm: float = 0.14,
    step_scale: float = 1.0,
) -> list[tuple[str, dict[str, Any]]]:
    """Generate 2–3 conservative parameter variations starting from the same accepted mesh.

    Supports ``tube_slice_correct``, ``contour_pull``, ``normal_push_pull``, and optional
    guarded ``adaptive_subdivide`` on coarse high-strain meshes.
    Returns list of (label, tool_params) tuples for ``deform_localized_region``.
    """
    if not plan.safe or plan.mask_spec is None:
        return []

    st = max(0.15, min(1.5, float(step_scale)))
    if plan.mode == "tube_slice_correct" and plan.slice_targets:
        templates: tuple[tuple[str, float, float, str, int, float, bool], ...] = (
            ("cand_slice_conservative", 0.72 * st, 1.00, "smoothstep", 1, 0.18, False),
            ("cand_slice_full", 1.00 * st, 1.10, "smoothstep", 1, 0.22, False),
            ("cand_slice_subdiv" if plan.adaptive_subdivide else "cand_slice_smooth", 0.90 * st, 1.15, "gaussian", 2, 0.20, bool(plan.adaptive_subdivide)),
        )
    else:
        templates = (
            ("cand_conservative", 0.72 * st, 1.00, "smoothstep", 2, 0.22, False),
            ("cand_balanced", 1.00 * st, 1.15, "smoothstep", 2, 0.25, False),
            ("cand_broad_subdiv" if plan.adaptive_subdivide else "cand_broad_gaussian", 0.92 * st, 1.30, "gaussian", 3, 0.24, bool(plan.adaptive_subdivide)),
        )
    cap = max(1, min(len(templates), int(max_candidates)))
    out: list[tuple[str, dict[str, Any]]] = []
    for label, s_mult, r_mult, falloff, sm_passes, sm_fac, do_sub in templates[:cap]:
        ms = plan.mask_spec.model_dump()
        ms["falloff_profile"] = falloff
        ms["falloff_radius_norm"] = round(min(0.45, float(ms["falloff_radius_norm"]) * r_mult), 4)
        ms["mask_id"] = f"{plan.mask_spec.mask_id}_{label}"
        ms["target_group_name"] = f"Forge3D_Target_{label}"
        ms["lock_group_name"] = f"Forge3D_Lock_{label}"

        cps = []
        for cp in plan.control_points:
            dlt = [round(float(x) * s_mult, 6) for x in cp.displacement_blender]
            cps.append(
                {
                    "position_blender": list(cp.position_blender),
                    "displacement_blender": dlt,
                    "radius_norm": round(min(0.45, float(cp.radius_norm) * r_mult), 4),
                }
            )
        if plan.mode == "tube_slice_correct":
            disp_param = round(max(0.15, min(1.25, s_mult)), 5)
            slices_raw = [sl.model_dump() for sl in plan.slice_targets]
        else:
            disp_param = round(
                max(
                    -float(max_displacement_norm),
                    min(float(max_displacement_norm), float(plan.displacement_scale_norm) * s_mult),
                ),
                5,
            )
            slices_raw = None

        params: dict[str, Any] = {
            "mode": plan.mode,
            "mask_spec": ms,
            "displacement_scale_norm": disp_param,
            "max_displacement_norm": float(max_displacement_norm),
            "direction_blender": list(plan.direction_blender) if plan.direction_blender else None,
            "control_points_blender": cps if cps else None,
            "slice_targets": slices_raw,
            "adaptive_subdivide": do_sub,
            "transition_smoothing_passes": sm_passes,
            "smoothing_factor": sm_fac,
            "enforce_internal_safety": True,
        }
        out.append((label, params))
    return out
