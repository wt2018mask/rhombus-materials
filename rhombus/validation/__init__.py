"""General zero-label dataset forensics, leak-free split, and cascade router APIs (v2).

Uses PEP 562 lazy attribute loading so stdlib-only environments (`universal_cascade`)
do not eagerly import heavy atomistic dependencies (`numpy`, `pymatgen`).
"""
from __future__ import annotations

from typing import Any

__all__ = [
    "AUDIT_SCHEMA",
    "CASCADE_PROFILE_SCHEMA",
    "FP_DEERR_CASCADE_PARETO_SCHEMA",
    "FrozenCascadeContract",
    "GENERAL_SPLIT_SCHEMA",
    "SequentialRiskMartingale",
    "UNIVERSAL_CASCADE_CONTRACT_SCHEMA",
    "UNIVERSAL_CASCADE_RESULT_SCHEMA",
    "audit_neb_pathway_file_zero_label",
    "audit_neb_pathways_zero_label",
    "build_compact_agent_digest",
    "build_fp_deerr_calibration_cascade_pareto",
    "build_frozen_cascade_contract",
    "calibrate_neyman_pearson_cascade",
    "clopper_pearson_upper_bound",
    "conformal_risk_upper_bound",
    "decide_universal_cascade_batch",
    "decide_universal_cascade_single",
    "evaluate_two_stage_cascade_policy",
    "load_frozen_cascade_contract",
    "profile_cascade_pareto_grid",
    "RhombusCascadeCalculator",
    "TRAJECTORY_AUDIT_SCHEMA",
    "TamperEvidentHashChainLedger",
    "TrajectoryAbortedError",
    "TrajectoryEarlyStopper",
    "audit_nonconservative_work_mismatch",
    "audit_trajectory_stream_payload",
    "cascade_guard",
    "split_structures_leak_free",
    "V2_STREAM_OVERLAP_SCHEMA",
    "VASP_LCLIMB_QUAL_SCHEMA",
    "audit_streaming_v2_composition_overlap",
    "audit_streaming_v2_overlap_files",
    "qualify_vasp_neb_bundle",
    "verify_ledger_jsonl_file",
    "SAMPLE_SIZE_PLAN_SCHEMA",
    "RELEASE_READINESS_SCHEMA",
    "min_accepted_samples_for_cp_bound",
    "plan_prospective_cohort_sample_size",
    "audit_cohort_sample_size_readiness",
    "audit_fp_deerr_0212_release_readiness",
    "audit_wbm_0228_release_readiness",
    "WBM_0228_GATE0_SCHEMA",
    "WBM_0228_EVAL_SCHEMA",
    "stage1_hull_uncertainty",
]

_UC_EXPORTS = frozenset({
    "FrozenCascadeContract", "SequentialRiskMartingale", "UNIVERSAL_CASCADE_CONTRACT_SCHEMA",
    "UNIVERSAL_CASCADE_RESULT_SCHEMA", "build_compact_agent_digest", "build_frozen_cascade_contract",
    "calibrate_neyman_pearson_cascade", "clopper_pearson_upper_bound", "conformal_risk_upper_bound",
    "decide_universal_cascade_batch", "decide_universal_cascade_single", "load_frozen_cascade_contract",
})
_CR_EXPORTS = frozenset({
    "CASCADE_PROFILE_SCHEMA", "FP_DEERR_CASCADE_PARETO_SCHEMA",
    "build_fp_deerr_calibration_cascade_pareto", "evaluate_two_stage_cascade_policy", "profile_cascade_pareto_grid",
})
_EQ_EXPORTS = frozenset({
    "V2_STREAM_OVERLAP_SCHEMA", "VASP_LCLIMB_QUAL_SCHEMA",
    "audit_streaming_v2_composition_overlap", "audit_streaming_v2_overlap_files", "qualify_vasp_neb_bundle",
})
_PI_EXPORTS = frozenset({
    "RhombusCascadeCalculator", "TRAJECTORY_AUDIT_SCHEMA", "TamperEvidentHashChainLedger",
    "TrajectoryAbortedError", "TrajectoryEarlyStopper", "audit_nonconservative_work_mismatch",
    "audit_trajectory_stream_payload", "cascade_guard", "verify_ledger_jsonl_file",
})
_PF_EXPORTS = frozenset({
    "AUDIT_SCHEMA", "GENERAL_SPLIT_SCHEMA",
    "audit_neb_pathway_file_zero_label", "audit_neb_pathways_zero_label", "split_structures_leak_free",
})


_SSP_EXPORTS = frozenset({"SAMPLE_SIZE_PLAN_SCHEMA", "RELEASE_READINESS_SCHEMA", "min_accepted_samples_for_cp_bound", "plan_prospective_cohort_sample_size", "audit_cohort_sample_size_readiness", "audit_fp_deerr_0212_release_readiness", "audit_wbm_0228_release_readiness"})

_WBM_EXPORTS = frozenset({"WBM_0228_GATE0_SCHEMA", "WBM_0228_EVAL_SCHEMA", "stage1_hull_uncertainty"})

def __getattr__(name: str) -> Any:
    if name in _WBM_EXPORTS:
        from . import wbm_hull_cascade_0228 as _wbm
        return getattr(_wbm, name)
    if name in _SSP_EXPORTS:
        from . import sample_size_planner as _ssp
        return getattr(_ssp, name)
    if name in _UC_EXPORTS:
        from . import universal_cascade as _uc
        return getattr(_uc, name)
    if name in _CR_EXPORTS:
        from . import cascade_router as _cr
        return getattr(_cr, name)
    if name in _EQ_EXPORTS:
        from . import epistemic_qualification as _eq
        return getattr(_eq, name)
    if name in _PI_EXPORTS:
        from . import physics_interceptor as _pi
        return getattr(_pi, name)
    if name in _PF_EXPORTS:
        from . import pathway_forensics as _pf
        return getattr(_pf, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
