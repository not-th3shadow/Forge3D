"""Phase 4.5 — Regional Reconstruction & Component Integration.

Independent high-resolution generation of localized regions (heads, hands, boots, equipment) using
dedicated regional references, aligned and stitched back onto the primary asset with depth-aware
seam blending, per-component checkpoints, and regression rollback.
"""

from forge3d.reconstruction.engine import RegionalReconstructionEngine
from forge3d.reconstruction.schemas import (
    ComponentReconstructionResult,
    ReconstructionCandidate,
    RegionalReconstructionSummary,
)
from forge3d.reconstruction.regional_refs import crop_regional_references

__all__ = [
    "RegionalReconstructionEngine",
    "ComponentReconstructionResult",
    "ReconstructionCandidate",
    "RegionalReconstructionSummary",
    "crop_regional_references",
]