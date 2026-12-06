"""Large-scale (N=215,488 unique prototypes) 2-stage WBM hull FinOps cascade & one-shot evaluation (0228)."""
from __future__ import annotations
import csv, gzip, hashlib, json, math
from pathlib import Path
from typing import Any, Mapping
from rhombus.validation.sample_size_planner import audit_cohort_sample_size_readiness
from rhombus.validation.universal_cascade import build_frozen_cascade_contract, clopper_pearson_upper_bound

WBM_0228_GATE0_SCHEMA = "rhombus-0228-wbm-hull-cascade-gate0-contract-v1"
WBM_0228_EVAL_SCHEMA = "rhombus-0228-wbm-hull-cascade-oneshot-evaluation-v1"
SPLIT_SALT = "rhombus-0228-wbm-split-v1"

FROZEN_WBM_ARCHIVES = {
    "wbm_summary": {"filename": "2023-12-13-wbm-summary.csv.gz", "bytes": 12745623, "md5": "1555268d3aa59d20262cb9d01ce0994b", "sha256": "adbdd8b24086d4888195d8894c77f6d5fb29ce33bbb5d7d3898b4d79e964dc54"},
    "mace_mp_0_fast": {"filename": "2026-11-19-mace-mp-0-discovery.csv.gz", "bytes": 1324336, "md5": "3bfe7826a613684a92a7dd28643cac9f", "sha256": "f1b6b185556b9729d4dacaa0db22922352426fe059c4c3fdb4f9fb1a3ce89911", "model_params": 4688656},
    "mace_mpa_0_slow": {"filename": "2024-12-09-discovery.csv.gz", "bytes": 1324924, "md5": "69c5b43ed1bc972ba623627438e7653b", "sha256": "8b6ae303e9dad595d10d449ba8b23f80aae377b537a94d5da84c98e895f75fd6", "model_params": 9063204},
}

def _sha(o: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("ascii")).hexdigest()

def stage1_hull_uncertainty(pred_e_hull_fast: float) -> float:
    return 1.0 / (1.0 + abs(float(pred_e_hull_fast)) / 0.05)

def verify_wbm_0228_archives(raw_dir: Path) -> dict[str, str]:
    d = Path(raw_dir); out: dict[str, str] = {}
    for k, sp in FROZEN_WBM_ARCHIVES.items():
        b = (d / sp["filename"]).read_bytes()
        if len(b) != sp["bytes"] or hashlib.md5(b).hexdigest() != sp["md5"] or hashlib.sha256(b).hexdigest() != sp["sha256"]:
            raise ValueError(f"WBM_ARCHIVE_HASH_MISMATCH:{k}")
        out[k] = sp["sha256"]
    return out

def _load_pred_csv(path: Path) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            try:
                v = float(r["e_form_per_atom"])
                out[r["material_id"]] = v if math.isfinite(v) else None
            except ValueError:
                out[r["material_id"]] = None
    return out

def _eval_split_rows(rows: list[tuple[str, str, float, bool, float | None, float | None]], *, fast_margin: float, slow_margin: float, dis_tau: float) -> dict[str, Any]:
    n = len(rows); pr = FROZEN_WBM_ARCHIVES["mace_mpa_0_slow"]["model_params"] / FROZEN_WBM_ARCHIVES["mace_mp_0_fast"]["model_params"]
    af = as_ = ab = sc = ke = f_be = s_be = 0; grps = set()
    for _, prt, hs, dstab, fe, se in rows:
        grps.add(prt)
        if fe is None or ((fe + hs) <= 0.0) != dstab: f_be += 1
        if se is None or ((se + hs) <= 0.0) != dstab: s_be += 1
        if fe is None: ab += 1; continue
        fh = fe + hs
        if abs(fh) > fast_margin:
            af += 1
            if (fh <= 0.0) != dstab: ke += 1
        else:
            sc += 1
            if se is None: ab += 1; continue
            sh = se + hs
            if abs(sh) <= slow_margin or abs(se - fe) > dis_tau: ab += 1
            else:
                as_ += 1
                if (sh <= 0.0) != dstab: ke += 1
    acc = af + as_; cp_hi = clopper_pearson_upper_bound(ke, acc, 0.05); qs = sc / n
    sb = n + sc * 5.0; pb = n + sc * pr
    return {
        "planned_crystals": n, "disjoint_prototype_groups": len(grps),
        "accept_fast_count": af, "accept_slow_count": as_, "accepted_total": acc, "abstained_or_escalated_dft_count": ab,
        "coverage": round(acc / n, 6), "slow_stage_invocations": sc, "slow_stage_invocation_fraction": round(qs, 6),
        "slow_relaxations_avoided_fraction": round(1.0 - qs, 6), "accepted_hull_misclassifications_k": ke,
        "empirical_false_accept_risk": round(ke / acc, 6), "clopper_pearson_95_upper_risk": round(cp_hi, 6),
        "conformal_upper_risk": round((ke + 1.0) / (acc + 1.0), 6),
        "unfiltered_fast_mace_mp0_risk": round(f_be / n, 6), "unfiltered_slow_mace_mpa0_risk": round(s_be / n, 6),
        "finops_cost_savings_vs_always_slow_1to5": round(1.0 - sb / (n * 5.0), 6),
        "finops_cost_savings_vs_always_both_1to5": round(1.0 - sb / (n * 6.0), 6),
        "param_flop_proxy_savings_vs_always_slow": round(1.0 - pb / (n * pr), 6),
    }

def _load_wbm_splits(raw_dir: Path) -> tuple[dict[str, str], list[tuple[str, str, float, bool, float | None, float | None]], list[tuple[str, str, float, bool, float | None, float | None]], int]:
    hashes = verify_wbm_0228_archives(raw_dir); d = Path(raw_dir)
    mp0 = _load_pred_csv(d / FROZEN_WBM_ARCHIVES["mace_mp_0_fast"]["filename"])
    mpa = _load_pred_csv(d / FROZEN_WBM_ARCHIVES["mace_mpa_0_slow"]["filename"])
    cal_r, held_r = [], []; excl = 0
    with gzip.open(d / FROZEN_WBM_ARCHIVES["wbm_summary"]["filename"], "rt", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["unique_prototype"] != "True": excl += 1; continue
            mid = row["material_id"]; prt = row["protostructure_spglib_initial_structure"].strip()
            de = float(row["e_form_per_atom_mp2020_corrected"]); dh = float(row["e_above_hull_mp2020_corrected_ppd_mp"])
            it = (mid, prt, dh - de, dh <= 0.0, mp0.get(mid), mpa.get(mid))
            if hashlib.sha256(f"{SPLIT_SALT}\0{prt}".encode("utf-8")).digest()[0] < 128: cal_r.append(it)
            else: held_r.append(it)
    return hashes, cal_r, held_r, excl

def _select_calibration_policy(cal_r: list[tuple[str, str, float, bool, float | None, float | None]], target_risk_alpha: float) -> tuple[float, float, dict[str, Any]]:
    best = None
    for fm in (0.04, 0.05, 0.06, 0.07, 0.08):
        for sm in (0.010, 0.015, 0.020):
            st = _eval_split_rows(cal_r, fast_margin=fm, slow_margin=sm, dis_tau=0.20)
            if st["clopper_pearson_95_upper_risk"] <= target_risk_alpha and st["coverage"] >= 0.80:
                c = (st["slow_stage_invocation_fraction"], st["clopper_pearson_95_upper_risk"], fm, sm, st)
                if best is None or c < best: best = c
    if best is None: raise RuntimeError("Calibration grid infeasible")
    return best[2], best[3], best[4]

def _build_gate0_doc(hashes: dict[str, str], n_cal: int, n_held: int, excl: int, g_cal: int, sfm: float, utau: float, ssm: float, alpha: float) -> dict[str, Any]:
    g0 = {"schema_version": WBM_0228_GATE0_SCHEMA, "observable": "THERMODYNAMIC_CONVEX_HULL_STABILITY_CLASSIFICATION", "observable_definition": "I(e_above_hull_mp2020_corrected_ppd_mp <= 0 eV/atom)", "non_conflation_notice": "Distinct from FP-DeErr DIRECTIONAL_DISCRETE_BARRIER (n_accepted=43, U_CP=20.04% domain-held).", "archive_sha256_bindings": hashes, "cohort_accounting": {"total_wbm_rows": n_cal+n_held+excl, "excluded_rows": {"unique_prototype_false_duplicates": excl}, "eligible_unique_prototype_rows": n_cal+n_held, "calibration_dev_rows": n_cal, "calibration_dev_disjoint_groups": g_cal, "heldout_eval_rows": n_held}, "frozen_policy": {"fast_model": "MACE-MP-0 (4.69M)", "slow_model": "MACE-MPA-0 (9.06M)", "fast_hull_margin_eV_per_atom": sfm, "fast_accept_uncertainty_tau": utau, "slow_hull_abstain_margin_eV_per_atom": ssm, "cross_model_disagreement_abstain_tau_eV_per_atom": 0.20, "target_risk_alpha": alpha, "confidence_delta": 0.05, "min_coverage": 0.80}, "claim_authorized": False, "unseen_generalization_claimed": False, "scientific_status": "SCIENTIFIC_NO_GO_ABSTAIN"}
    g0["contract_canonical_sha256"] = _sha(g0); return g0

def run_wbm_0228_calibration_and_oneshot_heldout(raw_dir: Path, *, target_risk_alpha: float = 0.05) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    hashes, cal_r, held_r, excl = _load_wbm_splits(raw_dir)
    sfm, ssm, c_sel = _select_calibration_policy(cal_r, target_risk_alpha)
    utau = round(stage1_hull_uncertainty(sfm), 8)
    obs = "THERMODYNAMIC_CONVEX_HULL_STABILITY_CLASSIFICATION"
    uc_doc = build_frozen_cascade_contract(contract_id="RHOMBUS-0228-WBM-HULL-CASCADE-V1", domain_tag=obs, target_risk_alpha=target_risk_alpha, confidence_delta=0.05, min_coverage=0.80, fast_cost_unit=1.0, slow_cost_unit=5.0, fast_accept_uncertainty_tau=utau, slow_disagreement_abstain_tau=0.20, calibration_n=c_sel["planned_crystals"], calibration_accepted_n=c_sel["accepted_total"], calibration_errors_k=c_sel["accepted_hull_misclassifications_k"]).to_dict()
    g0 = _build_gate0_doc(hashes, len(cal_r), len(held_r), excl, c_sel["disjoint_prototype_groups"], sfm, utau, ssm, target_risk_alpha)
    h_res = _eval_split_rows(held_r, fast_margin=sfm, slow_margin=ssm, dis_tau=0.20)
    rdy = audit_cohort_sample_size_readiness(cohort_id="WBM_0228_HELDOUT_HULL_CASCADE", observed_total_n=h_res["planned_crystals"], observed_accepted_n=h_res["accepted_total"], observed_severe_errors_k=h_res["accepted_hull_misclassifications_k"], observed_disjoint_groups=h_res["disjoint_prototype_groups"], target_risk_alpha=target_risk_alpha, confidence_delta=0.05, min_coverage=0.80, min_disjoint_groups=1000)
    ev = {"schema_version": WBM_0228_EVAL_SCHEMA, "gate0_contract_sha256": g0["contract_canonical_sha256"], "universal_cascade_contract_sha256": uc_doc["contract_canonical_sha256"], "heldout_tuning_performed": False, "calibration_dev_selected_summary": c_sel, "heldout_eval_one_shot_summary": h_res, "sample_size_readiness_audit": rdy, "disclosures": ["RETROSPECTIVE_PUBLIC_BENCHMARK_NOT_UNSEEN_EXPOSURE_PROOF", "UPSTREAM_MPTRJ_SALEX_LINEAGE_UNATTESTED", "THERMODYNAMIC_HULL_DOES_NOT_CERTIFY_ION_MIGRATION_BARRIER"], "claim_authorized": False, "scientific_status": "SCIENTIFIC_NO_GO_ABSTAIN"}
    ev["evaluation_canonical_sha256"] = _sha(ev); return g0, uc_doc, ev
