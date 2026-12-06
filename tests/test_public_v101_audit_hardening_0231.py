"""Regression tests for 0231 public v1.0.1 audit hardening."""
from __future__ import annotations
import gzip, json
from pathlib import Path
import numpy as np
from pymatgen.core import Lattice, Structure
from rhombus.paper_repro import reproduce_paper_tables
from rhombus.validation.epistemic_qualification import audit_streaming_v2_overlap_files
from rhombus.validation.pathway_forensics import _mic_disp_fast
from rhombus.validation.physics_interceptor import TrajectoryEarlyStopper, _min_pair_distance
from rhombus.validation.sample_size_planner import audit_cohort_sample_size_readiness, plan_prospective_cohort_sample_size

ROOT = Path(__file__).resolve().parents[1]


def test_triclinic_mic_exact_on_skewed_cell() -> None:
    lat = np.array([[4.0, 0.0, 0.0], [3.5, 2.0, 0.0], [0.0, 0.0, 10.0]], dtype=float)
    f0 = np.array([[0.0, 0.0, 0.0]])
    f1 = np.array([[0.45, 0.45, 0.0]])
    naive = float(np.linalg.norm(((f1 - f0) - np.round(f1 - f0)) @ lat))
    exact = float(_mic_disp_fast(lat, f0, f1)[0])
    assert exact < naive - 0.1
    d_pair = _min_pair_distance([[0.0, 0.0, 0.0], (f1[0] @ lat).tolist()], cell=lat, pbc=True)
    assert abs(d_pair - exact) < 1e-9


def test_lipschitz_certified_vs_heuristic_abort() -> None:
    st_h = TrajectoryEarlyStopper(energy_ceiling_eV=0.5, trust_radius_remaining_A=0.4, min_steps_before_lipschitz_prune=1)
    r_h = st_h.observe_step(energy_eV=2.0, forces_eV_per_A=[[0.5, 0.0, 0.0]], positions_A=[[0.0, 0.0, 0.0]])
    assert r_h["reason_code"] == "ABORT_HEURISTIC_FORCE_EXTRAPOLATION"
    assert r_h["details"]["mathematically_certified_lower_bound"] is False

    st_c = TrajectoryEarlyStopper(energy_ceiling_eV=0.5, trust_radius_remaining_A=0.4, certified_lipschitz_bound_eV_A=2.0, min_steps_before_lipschitz_prune=1)
    r_c = st_c.observe_step(energy_eV=2.0, forces_eV_per_A=[[0.5, 0.0, 0.0]], positions_A=[[0.0, 0.0, 0.0]])
    assert r_c["reason_code"] == "ABORT_LIPSCHITZ_LOWER_BOUND_EXCEEDED"
    assert r_c["details"]["conditional_mathematical_bound"] is True and r_c["details"]["caller_bound_verified"] is False


def test_cluster_cp_kish_disclosure_streaming_and_live_table5(tmp_path: Path) -> None:
    plan = plan_prospective_cohort_sample_size(target_risk_alpha=0.10, confidence_delta=0.05)
    assert "KISH_DESIGN_EFFECT" in plan["methodology_disclosure"]
    rdy = audit_cohort_sample_size_readiness(cohort_id="c1", observed_total_n=100, observed_accepted_n=80, observed_severe_errors_k=2, observed_disjoint_groups=50, observed_error_clusters=2)
    assert rdy["conservative_cluster_level_cp_upper_risk"] > rdy["observed_clopper_pearson_upper_risk"]

    st = Structure(Lattice.cubic(4.0), ["Li", "F"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    t_p = tmp_path / "t.json"
    t_p.write_text(json.dumps({"records": [{"record_id": "t1", "structure": st.as_dict()}]}), encoding="utf-8")
    s_p = tmp_path / "s.jsonl.gz"
    s_p.write_bytes(gzip.compress((json.dumps({"frame_id": "f1", "structure": st.as_dict()}) + "\n").encode("utf-8")))
    rep = audit_streaming_v2_overlap_files(t_p, s_p)
    assert rep["source_frames_streamed"] == 1 and len(rep["source_stream_sha256"]) == 64

    live = reproduce_paper_tables(ROOT, run_g0g1_live=False, run_benchmarks_live=True)
    assert live["table_5_benchmark_environment"] is not None
    assert all(r["measurement_mode"] == "LIVE_EXECUTED_BENCHMARK" for r in live["table_5_kernel_performance_summary"])
