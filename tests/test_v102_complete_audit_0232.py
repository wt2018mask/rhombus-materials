"""Exhaustive v1.0.2 verification: 200 random triclinic MIC cells, cluster CP gate enforcement, and full 5-module live Table 5."""
from __future__ import annotations
from pymatgen.core import Lattice
from pathlib import Path
import numpy as np
from rhombus.paper_repro import reproduce_paper_tables
from rhombus.validation.pathway_forensics import _mic_disp_fast
from rhombus.validation.physics_interceptor import _min_pair_distance
from rhombus.validation.sample_size_planner import audit_cohort_sample_size_readiness

ROOT = Path(__file__).resolve().parents[1]


def test_triclinic_mic_matches_bruteforce_across_200_random_skewed_lattices() -> None:
    rng = np.random.default_rng(2026)

    for _ in range(200):
        while True:
            lat = rng.uniform(-5.0, 5.0, size=(3, 3))
            if abs(np.linalg.det(lat)) > 8.0:
                break
        f0 = rng.uniform(0.0, 1.0, size=(1, 3))
        f1 = rng.uniform(0.0, 1.0, size=(1, 3))
        df = f1 - f0
        ref = float(Lattice(lat).get_all_distances(f0, f1)[0, 0])
        got_pf = float(_mic_disp_fast(lat, f0, f1)[0])
        got_pi = _min_pair_distance([(f0[0] @ lat).tolist(), (f1[0] @ lat).tolist()], cell=lat, pbc=True)
        assert abs(got_pf - ref) < 1e-10
        assert abs(got_pi - ref) < 1e-10


def test_cluster_cp_gate_blocks_release_when_item_cp_passes_but_cluster_cp_fails() -> None:
    res = audit_cohort_sample_size_readiness(
        cohort_id="clustered-fail", observed_total_n=200, observed_accepted_n=180,
        observed_severe_errors_k=8, observed_disjoint_groups=80, observed_error_clusters=5,
        target_risk_alpha=0.10, confidence_delta=0.05, min_disjoint_groups=75,
    )
    assert res["observed_clopper_pearson_upper_risk"] <= 0.10
    assert res["conservative_cluster_level_cp_upper_risk"] > 0.10
    assert "CLUSTER_LEVEL_CLOPPER_PEARSON_UPPER_BOUND_EXCEEDS_ALPHA" in res["blockers"]
    assert res["release_sample_size_gate"] == "HOLD_PUBLIC_RELEASE_INSUFFICIENT_SAMPLE_SIZE"


def test_live_table5_benchmarks_all_five_modules_by_default() -> None:
    rep = reproduce_paper_tables(ROOT, run_g0g1_live=False)
    t5 = rep["table_5_kernel_performance_summary"]
    assert len(t5) == 5
    assert rep["table_5_benchmark_environment"] is not None
    assert all(r["measurement_mode"] == "LIVE_EXECUTED_BENCHMARK" for r in t5)
