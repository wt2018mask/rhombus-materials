"""Tests for 0229 deterministic paper reproduction, receipt SHA-256 verification, and manuscripts."""
from __future__ import annotations
import json
from pathlib import Path
import pytest
import rhombus
from rhombus.cli import main as cli_main
from rhombus.paper_repro import CANONICAL_RECEIPTS, reproduce_paper_tables

ROOT = Path(__file__).resolve().parents[1]

def test_reproduce_paper_tables_verifies_receipts_and_exact_metrics(capsys) -> None:
    rep = reproduce_paper_tables(ROOT, run_g0g1_live=True)
    assert rep["receipts_verified_count"] == len(CANONICAL_RECEIPTS) == 8
    assert rep["claim_authorized"] is False and rep["unseen_generalization_claimed"] is False
    assert rep["hamiltonian_physics_qualified"] is False and rep["scientific_status"] == "SCIENTIFIC_NO_GO_ABSTAIN"
    t1 = rep["table_1_fp_deerr_forensics"]
    assert t1["total_pathways"] == 154 and t1["excluded_total"] == 48 and t1["eligible_li_direct"] == 106
    assert t1["perp_force_le_0p055"] == 107 and t1["raw_force_le_0p055"] == 2
    t2 = rep["table_2_g0g1_counterexample"]
    assert t2["live_reproduced"] is True and t2["certified_qualification"] == "CERTIFIED_ANALYTIC_SUBDOMAIN"
    t3 = rep["table_3_fp_deerr_selective_and_cascade"]
    assert t3["heldout_accepted"] == 43 and t3["heldout_planned"] == 53 and t3["heldout_k_errors"] == 4
    assert t3["vs_mace_mp_0_small"] == "DEMONSTRATED" and t3["vs_mace_mpa_0_medium"] == "NOT_DEMONSTRATED"
    assert abs(t3["cascade_0216_q035_cpu_savings_vs_medium"] - 0.304) < 0.002 and t3["cascade_0216_heldout_accessed"] is False
    t4 = rep["table_4_wbm_large_n_hull_cascade"]
    assert t4["total_wbm_rows"] == 256963 and t4["excluded_duplicate_prototypes"] == 41475
    assert t4["eligible_unique_prototypes"] == 215488 and t4["heldout_planned_crystals"] == 107659
    assert t4["heldout_accepted"] == 95303 and t4["u_cp_95"] <= 0.05 and t4["release_gate"] == "READY_FOR_FINITE_SAMPLE_DISCLOSURE"
    assert len(rep["table_5_kernel_performance_summary"]) == 5 and callable(rhombus.reproduce_paper_tables)
    for fmt in ("json", "markdown", "sarif"):
        assert cli_main(["reproduce-paper", "--repo-root", str(ROOT), "--skip-g0g1-live", "--format", fmt]) == 0
        out = capsys.readouterr().out
        if fmt == "sarif": assert json.loads(out)["runs"][0]["results"][0]["ruleId"] == "RHOMBUS-REPRO-001"

def test_reproduce_paper_fails_closed_on_tampered_receipt(tmp_path: Path) -> None:
    (tmp_path / "data/development").mkdir(parents=True)
    for rel, _ in CANONICAL_RECEIPTS.values(): (tmp_path / rel).write_bytes((ROOT / rel).read_bytes())
    bad = tmp_path / CANONICAL_RECEIPTS["uc_0222"][0]
    bad.write_bytes(bad.read_bytes() + b" ")
    with pytest.raises(ValueError, match="RECEIPT_SHA256_MISMATCH"):
        reproduce_paper_tables(tmp_path, run_g0g1_live=False)

def test_manuscripts_and_readme_invariants() -> None:
    joss = (ROOT / "docs/paper/paper.md").read_text(encoding="utf-8")
    bib = (ROOT / "docs/paper/paper.bib").read_text(encoding="utf-8")
    meth = (ROOT / "docs/paper/MANUSCRIPT_METHODOLOGY_DRAFT.md").read_text(encoding="utf-8")
    for tok in ("41,475", "215,488", "4.6156%", "107/109", "2/109", "claim_authorized = False", "SCIENTIFIC_NO_GO_ABSTAIN"):
        assert tok in joss and tok in meth
    assert "@article{clopper1934" in bib and "@dataset{fpdeerr2025" in bib
    assert len((ROOT / "README.md").read_text(encoding="utf-8").splitlines()) <= 120
