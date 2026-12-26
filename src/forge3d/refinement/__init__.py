"""Forge3D Phase 4A — Transactional, deterministic-first geometry refinement package.

Core loop:
    Inspect -> Consolidate -> Classify Evidence -> Authorize -> Localize ->
    Propose -> Working Copy -> Checkpoint -> Repair -> Reinspect ->
    Evaluate Protected Regions -> Accept or Automatic Rollback -> Record Results

Default mode is ``suggest_only``. Uncorroborated AI-only observations (Tier 3)
can never independently authorize geometry modifications.
"""

from forge3d.refinement.authority import (
    OPERATION_RISK_TIERS,
    authorize_repair,
    check_reference_alignment_compatibility,
)
from forge3d.refinement.clustering import (
    classify_cluster_evidence,
    consolidate_findings_to_clusters,
)
from forge3d.refinement.cutter import build_safe_boolean_cutter
from forge3d.refinement.engine import RefinementEngine
from forge3d.refinement.evaluator import (
    compute_spatial_protected_evaluation,
    evaluate_repair_candidate,
)
from forge3d.refinement.sandbox import (
    WorkingCopySandbox,
    compute_file_sha256,
    recover_incomplete_refinement_runs,
)
from forge3d.refinement.schemas import (
    AcceptanceVerdict,
    AlignmentCompatibilityResult,
    ApprovalMode,
    AuthorizationDecision,
    CategoryCheckResult,
    CutterVolumeSpec,
    DefectCluster,
    EvidenceQuality,
    EvidenceTier,
    LocalizationAccuracyClass,
    OperationRiskTier,
    ProtectedRegionEvaluation,
    ProtectedRegionSpec,
    RefinementBudget,
    RefinementRunSummary,
    RefinementStepRecord,
    RepairProposal,
    TransactionState,
)
from forge3d.refinement.transaction import RepairTransaction

__all__ = [
    "OPERATION_RISK_TIERS",
    "AcceptanceVerdict",
    "AlignmentCompatibilityResult",
    "ApprovalMode",
    "AuthorizationDecision",
    "CategoryCheckResult",
    "CutterVolumeSpec",
    "DefectCluster",
    "EvidenceQuality",
    "EvidenceTier",
    "LocalizationAccuracyClass",
    "OperationRiskTier",
    "ProtectedRegionEvaluation",
    "ProtectedRegionSpec",
    "RefinementBudget",
    "RefinementEngine",
    "RefinementRunSummary",
    "RefinementStepRecord",
    "RepairProposal",
    "RepairTransaction",
    "TransactionState",
    "WorkingCopySandbox",
    "authorize_repair",
    "build_safe_boolean_cutter",
    "check_reference_alignment_compatibility",
    "classify_cluster_evidence",
    "compute_file_sha256",
    "compute_spatial_protected_evaluation",
    "consolidate_findings_to_clusters",
    "evaluate_repair_candidate",
    "recover_incomplete_refinement_runs",
]
