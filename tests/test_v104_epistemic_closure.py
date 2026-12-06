from __future__ import annotations
import numpy as np
from rhombus.validation.pathway_forensics import _mic_disp_fast
from rhombus.validation.physics_interceptor import TrajectoryEarlyStopper
from rhombus.validation.sample_size_planner import audit_cohort_sample_size_readiness

def test_cluster_cp_gate_blocks_unverified_bypass_and_accepts_verified_mapping() -> None:
    res = audit_cohort_sample_size_readiness(cohort_id="bypass", observed_total_n=200, observed_accepted_n=180, observed_severe_errors_k=8, observed_disjoint_groups=80, observed_error_clusters=1, target_risk_alpha=0.10, confidence_delta=0.05, min_disjoint_groups=75)
    assert res["cluster_gate_mode"] == "CONSERVATIVE_WORST_CASE_UNATTESTED" and res["cluster_cp_error_clusters_used"] == 8
    assert res["release_sample_size_gate"] == "HOLD_PUBLIC_RELEASE_INSUFFICIENT_SAMPLE_SIZE"
    recs = [{"sample_id": f"s{i}", "cluster_id": "c0" if i < 8 else f"c{i % 80}", "is_error": i < 8} for i in range(180)]
    ok = audit_cohort_sample_size_readiness(cohort_id="verified", observed_total_n=200, observed_accepted_n=180, observed_severe_errors_k=8, observed_disjoint_groups=80, sample_cluster_records=recs, target_risk_alpha=0.10, confidence_delta=0.05, min_disjoint_groups=75)
    assert ok["cluster_gate_mode"] == "CALLER_SUPPLIED_SAMPLE_CLUSTER_MAPPING_HASHED" and ok["cluster_cp_error_clusters_used"] == 1 and len(ok["cluster_mapping_sha256"]) == 64
    assert ok["release_sample_size_gate"] == "READY_FOR_FINITE_SAMPLE_DISCLOSURE"

def test_triclinic_mic_unimodular_basis_invariance_and_lipschitz_provenance() -> None:
    lat = np.array([[4.0, 0.0, 0.0], [1.2, 3.8, 0.0], [0.5, 0.7, 5.1]], dtype=float)
    u = np.array([[1, 2, -1], [0, 1, 3], [0, 0, 1]], dtype=float)
    f0, f1 = np.array([[0.1, 0.2, 0.3]]), np.array([[0.7, 0.8, 0.9]])
    u_inv = np.linalg.inv(u)
    assert abs(float(_mic_disp_fast(lat, f0, f1)[0]) - float(_mic_disp_fast(u @ lat, f0 @ u_inv, f1 @ u_inv)[0])) < 1e-10
    st = TrajectoryEarlyStopper(energy_ceiling_eV=0.5, trust_radius_remaining_A=0.4, certified_lipschitz_bound_eV_A=2.0, min_steps_before_lipschitz_prune=1)
    assert st.observe_step(energy_eV=2.0, forces_eV_per_A=[[0.5, 0.0, 0.0]], positions_A=[[0.0, 0.0, 0.0]])["details"]["bound_source"] == "CALLER_SUPPLIED_ASSUMPTION_UNVERIFIED_BY_RHOMBUS"
