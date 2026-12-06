"""Deterministic paper table reproduction & SHA-256 receipt verifier (0229)."""
from __future__ import annotations
import hashlib, os, platform, statistics, sys, time
from pathlib import Path
from typing import Any
from rhombus._safe_io import loads_strict_json, read_regular_nofollow
from rhombus.validation.universal_cascade import clopper_pearson_upper_bound

PAPER_REPRO_SCHEMA = "rhombus-0229-paper-reproduction-v1"
_D = "data/development/"
CANONICAL_RECEIPTS: dict[str, tuple[str, str]] = {
    "fp_deerr_0207": (_D + "fp_deerr_0207_blind_cohort_audit_v1.json", "36e1199be8bddba77e558ea91ed57dddbd8c2827d7aecbbe0a77cd2909298ab4"),
    "fp_deerr_0210": (_D + "fp_deerr_0210_gate0_frozen_contract_v1.json", "99b3be98c90baf44d4797d5841d1a15872e4c54ddb223a520bea8c6492ccb641"),
    "fp_deerr_0212": (_D + "fp_deerr_0212_gate2_selective_evaluation_v1.json", "ef3e78d5183c14d3e6431c3d7398bfca188e567ab9e9dae7c491a6fff58f4dc5"),
    "fp_deerr_0216": (_D + "fp_deerr_0216_calibration_cascade_pareto_v1.json", "3ff8a64f241c4e9864dc9e5c9c29f5ac09ca7df98104ba6de60bf839dc68bd8b"),
    "uc_0222": (_D + "universal_cascade_0222_default_contract_v1.json", "e93ca79ffe183da9f73400e91a7514e7f38e32b88d5480a97a031774a2e0e0fa"),
    "wbm_0228_gate0": (_D + "wbm_0228_gate0_frozen_contract_v1.json", "b19b8322d31bbc143ea2a54a5741e9114edce4d2636fb3d495fee44054007ca0"),
    "wbm_0228_eval": (_D + "wbm_0228_oneshot_heldout_evaluation_v1.json", "fd072356a0fa161ce7181e423a97d9a173735e26f4d8de4cfaa6e62bb0e4974b"),
    "wbm_0228_uc": (_D + "wbm_0228_universal_cascade_contract_v1.json", "127f5e772696a1848e4b0e15f719b099ca6b33adf98f74ff5f4af3f4a3147ead"),
}

def _load(root: Path, k: str) -> tuple[dict[str, Any], str]:
    rel, exp = CANONICAL_RECEIPTS[k]
    raw = read_regular_nofollow(root / rel, max_bytes=2 * 1024 * 1024, label=rel)
    obs = hashlib.sha256(raw).hexdigest()
    if obs != exp: raise ValueError(f"RECEIPT_SHA256_MISMATCH:{k}:{obs}!={exp}")
    doc = loads_strict_json(raw, context=rel)
    if not isinstance(doc, dict): raise ValueError(f"RECEIPT_OBJECT_REQUIRED:{k}")
    return doc, obs

def _live_t5(root: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from rhombus.validation.universal_cascade import decide_universal_cascade_batch, decide_universal_cascade_single, load_frozen_cascade_contract
    from rhombus.validation.physics_interceptor import audit_trajectory_stream_payload
    import importlib.metadata as _im
    def _pv(n: str) -> str | None:
        try: return _im.version(n)
        except Exception: return None
    def _med(fn, n: int = 5) -> float:
        fn(); ts = [(time.perf_counter(), fn(), time.perf_counter()) for _ in range(n)]
        return statistics.median([(c - a) * 1e3 for a, _, c in ts])
    env = {"python": sys.version.split()[0], "platform": platform.platform(), "processor": platform.processor(), "cpu_count": os.cpu_count(), "numpy": _pv("numpy"), "scipy": _pv("scipy"), "benchmark_repeats": 5}
    c = load_frozen_cascade_contract(root / "data/development/universal_cascade_0222_default_contract_v1.json")
    t0 = time.perf_counter()
    for _ in range(500): decide_universal_cascade_single(c, item_id="w", fast_score=0.3, fast_uncertainty=0.1)
    su = (time.perf_counter() - t0) * 1e6 / 500.0
    b = [{"item_id": f"b-{i}", "fast_score": 0.25, "fast_uncertainty": (i % 100) / 200.0} for i in range(10000)]
    pm = _med(lambda: decide_universal_cascade_batch(c, b, summary_only=True, force_stdlib=True))
    st = [{"energy_eV": 2.5 + 0.5 * (0.8 * 0.92 ** s) ** 2, "forces_eV_per_A": [[-(0.8 * 0.92 ** s), 0.0, 0.0], [0.0, 0.0, 0.0]], "positions_A": [[0.8 * 0.92 ** s, 0.0, 0.0], [3.0, 0.0, 0.0]]} for s in range(40)]
    tr = audit_trajectory_stream_payload({"trajectory_id": "bench", "energy_ceiling_eV": 0.8, "trust_radius_remaining_A": 0.4, "steps": st})
    from rhombus.reporting import format_cli_payload
    format_cli_payload(tr, fmt="sarif", subcommand="audit-trajectory"); _rs = [(time.perf_counter(), format_cli_payload(tr, fmt="sarif", subcommand="audit-trajectory"), time.perf_counter()) for _ in range(5)]; _rt = [(c - a) * 1e3 for a, _, c in _rs]; r_ms = statistics.median(_rt)
    seg_val, seg_mode = "SKIPPED_NO_ATOMISTIC", "SKIPPED_MISSING_OPTIONAL_DEPENDENCY"
    try:
        from rhombus.transport.certified_segment_bound import reproduce_diagonal_edge_counterexample
        t_s0 = time.perf_counter(); reproduce_diagonal_edge_counterexample(); seg_val, seg_mode = f"{(time.perf_counter() - t_s0)*1e3:.2f}ms (certified B&B)", "LIVE_EXECUTED_BENCHMARK"
    except ImportError: pass
    eq_val, eq_mode = "SKIPPED_NO_ATOMISTIC", "SKIPPED_MISSING_OPTIONAL_DEPENDENCY"
    try:
        from pymatgen.core import Lattice, Structure
        from rhombus.validation.epistemic_qualification import audit_streaming_v2_composition_overlap
        st0 = Structure(Lattice.cubic(4.0), ["Li", "F"], [[0, 0, 0], [0.5, 0.5, 0.5]])
        t_e0 = time.perf_counter(); audit_streaming_v2_composition_overlap([{"record_id": "t1", "structure": st0.as_dict()}], [{"frame_id": "f1", "structure": st0.as_dict()}]); eq_val, eq_mode = f"{(time.perf_counter() - t_e0)*1e3:.2f}ms (O(|T|) stream)", "LIVE_EXECUTED_BENCHMARK"
    except ImportError: pass
    return [
        {"module": "0222 universal_cascade", "metric": "single/10k", "value": f"{su:.2f}us / {pm:.2f}ms(py)", "measurement_mode": "LIVE_EXECUTED_BENCHMARK"},
        {"module": "0223 physics_interceptor", "metric": "early-abort", "value": f"{tr['compute_step_speedup_factor']:.1f}x ({tr['early_abort_event']['reason_code']})", "measurement_mode": "LIVE_EXECUTED_BENCHMARK"},
        {"module": "0224 segment_bound", "metric": "certified-B&B", "value": seg_val, "measurement_mode": seg_mode},
        {"module": "0225 cli_reporting", "metric": "sarif-render", "value": f"{r_ms:.2f}ms / JSON,MD,SARIF2.1", "measurement_mode": "LIVE_EXECUTED_BENCHMARK"},
        {"module": "0226 epistemic_qual", "metric": "v2-stream", "value": eq_val, "measurement_mode": eq_mode},
    ], env


def reproduce_paper_tables(repo_root: Path = Path("."), *, run_g0g1_live: bool = True, run_benchmarks_live: bool = True) -> dict[str, Any]:
    root = Path(repo_root); docs = {}; hashes = {}
    for k in CANONICAL_RECEIPTS: docs[k], hashes[k] = _load(root, k)
    r07, r10, r12, r16, r28g, r28e = docs["fp_deerr_0207"], docs["fp_deerr_0210"], docs["fp_deerr_0212"], docs["fp_deerr_0216"], docs["wbm_0228_gate0"], docs["wbm_0228_eval"]
    cb10 = r10["cohort_and_split_binding"]
    t1 = {"total_pathways": r07["total_pathways"], "excluded_total": r07["na_pathway_count"] + len(cb10["excluded_li_pathways"]), "excluded_na": r07["na_pathway_count"], "excluded_li_pathways": cb10["excluded_li_pathways"], "eligible_li_direct": cb10["eligible_li_pathways"], "perp_force_le_0p055": r07["perp_force_le_0p055_count"], "raw_force_le_0p055": r07["raw_force_le_0p055_count"], "li_pathway_count": r07["li_pathway_count"], "disqualified_observable": r10["observable_contract"]["disqualified_observable"], "primary_observable": r10["observable_contract"]["primary_observable"]}
    t2: dict[str, Any] = {"live_reproduced": False, "reason": "SKIPPED_BY_FLAG", "hamiltonian_physics_qualified": False}
    if run_g0g1_live:
        try:
            from rhombus.transport.certified_segment_bound import reproduce_diagonal_edge_counterexample
            ce = reproduce_diagonal_edge_counterexample(); ed = ce["certified_pairwise_diagonal_edge"]
            t2.update({"live_reproduced": True, "reason": None, "voxel_26_barrier_eV": round(ce["priority4_voxel_26_barrier_3d_eV"], 6), "missed_barrier_eV": round(ce["priority4_diagonal_witness_missed_barrier_eV"], 6), "certified_qualification": ed["qualification"], "hidden_excess_lb_eV": round(ed["certified_hidden_excess_lower_bound_eV"], 6)})
        except ImportError: t2["reason"] = "ATOMISTIC_EXTRAS_NOT_INSTALLED"
    pid = r12["frozen_calibration_policy"]["policy_id"]; h12 = r12["heldout_eval_one_shot_summaries"][pid]
    na12 = int(h12["accepted_pathways"]); k12 = int(round(float(h12["false_accept_risk"]) * na12))
    q35 = next(p for p in r16["pareto_summary"] if abs(p["parameters"]["stage2_budget_fraction"] - 0.35) < 1e-6)
    t3 = {"heldout_accepted": na12, "heldout_planned": int(h12["planned_pathways"]), "heldout_coverage": round(float(h12["coverage"]), 6), "heldout_empirical_risk": round(float(h12["false_accept_risk"]), 6), "heldout_k_errors": k12, "heldout_u_cp_95": round(clopper_pearson_upper_bound(k12, na12, 0.05), 6), "vs_mace_mp_0_small": r12["heldout_paired_comparisons"]["vs_MACE_MP_0_SMALL"]["utility_outcome"], "vs_mace_mpa_0_medium": r12["heldout_paired_comparisons"]["vs_MACE_MPA_0_MEDIUM"]["utility_outcome"], "cascade_0216_q035_cpu_savings_vs_medium": q35["compute_accounting"]["cpu_savings_vs_always_slow_fraction"], "cascade_0216_heldout_accessed": r16["heldout_eval_accessed"]}
    h28 = r28e["heldout_eval_one_shot_summary"]; ca28 = r28g["cohort_accounting"]
    t4 = {"observable": r28g["observable"], "total_wbm_rows": ca28["total_wbm_rows"], "excluded_duplicate_prototypes": ca28["excluded_rows"]["unique_prototype_false_duplicates"], "eligible_unique_prototypes": ca28["eligible_unique_prototype_rows"], "heldout_planned_crystals": h28["planned_crystals"], "heldout_disjoint_groups": h28["disjoint_prototype_groups"], "heldout_accepted": h28["accepted_total"], "heldout_coverage": h28["coverage"], "slow_relaxations_avoided_fraction": h28["slow_relaxations_avoided_fraction"], "finops_cost_savings_1to5": h28["finops_cost_savings_vs_always_slow_1to5"], "finops_cost_savings_vs_both": h28["finops_cost_savings_vs_always_both_1to5"], "empirical_risk": h28["empirical_false_accept_risk"], "unfiltered_fast_risk": h28["unfiltered_fast_mace_mp0_risk"], "unfiltered_slow_risk": h28["unfiltered_slow_mace_mpa0_risk"], "u_cp_95": h28["clopper_pearson_95_upper_risk"], "release_gate": r28e["sample_size_readiness_audit"]["release_sample_size_gate"]}
    t5 = [{"module": "0222 universal_cascade", "metric": "single/10k", "value": "1.72us / 8.27ms(py), 10.80ms(np)"}, {"module": "0223 physics_interceptor", "metric": "early-abort", "value": "5x-20x (20.0x infeasible)"}, {"module": "0224 segment_bound", "metric": "tensor/MST", "value": "171.1x / 7.0x"}, {"module": "0225 cli_reporting", "metric": "cold/fmt", "value": "<140ms / JSON,MD,SARIF2.1"}, {"module": "0226 epistemic_qual", "metric": "v2/CI-NEB", "value": "O(|T|) v2 + LCLIMB=.TRUE."}]
    b_env = None
    if run_benchmarks_live: t5, b_env = _live_t5(root)
    else: t5 = [{**r, "measurement_mode": "REFERENCE_RECORDED_BENCHMARK"} for r in t5]
    return {"schema_version": PAPER_REPRO_SCHEMA, "table_5_benchmark_environment": b_env, "receipts_verified_count": len(hashes), "verified_receipt_sha256": hashes, "table_1_fp_deerr_forensics": t1, "table_2_g0g1_counterexample": t2, "table_3_fp_deerr_selective_and_cascade": t3, "table_4_wbm_large_n_hull_cascade": t4, "table_5_kernel_performance_summary": t5, "claim_authorized": False, "unseen_generalization_claimed": False, "hamiltonian_physics_qualified": False, "scientific_status": "SCIENTIFIC_NO_GO_ABSTAIN"}
