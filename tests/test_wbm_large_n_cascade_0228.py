# Regression tests for 0228 large-N (107,659 heldout crystals) WBM 2-stage FinOps cascade & finite-sample readiness.
from __future__ import annotations
import json
from pathlib import Path
import rhombus
from rhombus.cli import main as cli_main
from rhombus.validation.universal_cascade import decide_universal_cascade_single, load_frozen_cascade_contract

ROOT = Path(__file__).resolve().parents[1]
G0_228 = ROOT / "data/development/wbm_0228_gate0_frozen_contract_v1.json"
UC_228 = ROOT / "data/development/wbm_0228_universal_cascade_contract_v1.json"
EV_228 = ROOT / "data/development/wbm_0228_oneshot_heldout_evaluation_v1.json"

def test_wbm_0228_receipts_hashes_and_finite_sample_disclosure_ready(capsys) -> None:
    g0 = json.loads(G0_228.read_text("utf-8"))
    ev = json.loads(EV_228.read_text("utf-8"))
    assert ev["gate0_contract_sha256"] == g0["contract_canonical_sha256"]
    assert ev["heldout_tuning_performed"] is False and ev["claim_authorized"] is False
    assert g0["cohort_accounting"]["excluded_rows"]["unique_prototype_false_duplicates"] == 41475
    h = ev["heldout_eval_one_shot_summary"]
    assert h["planned_crystals"] == 107659 and h["disjoint_prototype_groups"] == 107003
    assert h["accepted_total"] == 95303 and h["clopper_pearson_95_upper_risk"] <= 0.05
    assert h["slow_relaxations_avoided_fraction"] > 0.69 and h["empirical_false_accept_risk"] < h["unfiltered_slow_mace_mpa0_risk"]

    rdy = rhombus.audit_wbm_0228_release_readiness(EV_228)
    assert rdy["release_sample_size_gate"] == "READY_FOR_FINITE_SAMPLE_DISCLOSURE"
    assert rdy["accepted_sample_deficit"] == 0 and rdy["disjoint_group_deficit"] == 0 and rdy["claim_authorized"] is False

    assert cli_main(["sample-size-plan", "--audit-0228", str(EV_228)]) == 0
    cli_rdy = json.loads(capsys.readouterr().out)
    assert cli_rdy["release_sample_size_gate"] == "READY_FOR_FINITE_SAMPLE_DISCLOSURE"

    contract = load_frozen_cascade_contract(UC_228)
    assert contract.risk_bound_certified is True and contract.clopper_pearson_upper_risk <= 0.05
    d_fast = decide_universal_cascade_single(contract, item_id="wbm-far-from-hull", fast_score=-0.25, fast_uncertainty=rhombus.stage1_hull_uncertainty(-0.25))
    d_esc = decide_universal_cascade_single(contract, item_id="wbm-near-hull", fast_score=-0.01, fast_uncertainty=rhombus.stage1_hull_uncertainty(-0.01))
    assert d_fast["decision"] == "ACCEPT_FAST" and d_esc["decision"] == "ESCALATE_TO_SLOW"
