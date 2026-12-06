"""Rhombus: Fail-closed evidence verification and compute-bounded selective routing."""
from __future__ import annotations

from typing import Any

__version__ = "1.0.1"

__all__ = [
    "__version__",
    "FrozenCascadeContract",
    "SequentialRiskMartingale",
    "audit_neb_pathway_file_zero_label",
    "audit_neb_pathways_zero_label",
    "bound_fixed_potential_segment_maximum",
    "bound_fixed_potential_segments_batch",
    "bound_periodic_3d_percolation_bottleneck",
    "bound_piecewise_linear_path_maximum",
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
    "reproduce_diagonal_edge_counterexample",
    "RhombusCascadeCalculator",
    "TamperEvidentHashChainLedger",
    "TrajectoryAbortedError",
    "TrajectoryEarlyStopper",
    "audit_nonconservative_work_mismatch",
    "audit_trajectory_stream_payload",
    "cascade_guard",
    "split_structures_leak_free",
    "audit_streaming_v2_composition_overlap",
    "audit_streaming_v2_overlap_files",
    "qualify_vasp_neb_bundle",
    "verify_ledger_jsonl_file",
    "min_accepted_samples_for_cp_bound",
    "plan_prospective_cohort_sample_size",
    "audit_cohort_sample_size_readiness",
    "audit_fp_deerr_0212_release_readiness",
    "audit_wbm_0228_release_readiness",
    "stage1_hull_uncertainty",
    "reproduce_paper_tables",
]


def __getattr__(name: str) -> Any:
    if name in ("bound_fixed_potential_segment_maximum", "bound_fixed_potential_segments_batch", "bound_periodic_3d_percolation_bottleneck", "bound_piecewise_linear_path_maximum", "reproduce_diagonal_edge_counterexample"):
        from .transport import certified_segment_bound
        return getattr(certified_segment_bound, name)
    if name == "reproduce_paper_tables":
        from . import paper_repro
        return paper_repro.reproduce_paper_tables
    if name in __all__ and name != "__version__":
        from . import validation
        return getattr(validation, name)
    raise AttributeError(f"module 'rhombus' has no attribute {name!r}")
