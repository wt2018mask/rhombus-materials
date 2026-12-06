"""Tests & microbenchmarks for 0222 universal cascade engine, risk bounds, CLI, and MCP."""
from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
import time

import pytest
from mcp.server.mcpserver.exceptions import ToolError
from scipy.stats import beta as scipy_beta

import rhombus
from rhombus.cli import main as cli_main
from rhombus.tools import list_tool_specs
from rhombus.tools.mcp_server import create_mcp_server
from rhombus.validation.universal_cascade import (
    SequentialRiskMartingale,
    build_frozen_cascade_contract,
    calibrate_neyman_pearson_cascade,
    clopper_pearson_upper_bound,
    conformal_risk_upper_bound,
    decide_universal_cascade_batch,
    decide_universal_cascade_single,
    load_frozen_cascade_contract,
)

ROOT = Path(__file__).resolve().parents[1]
CONTRACT_0222 = ROOT / "data" / "development" / "universal_cascade_0222_default_contract_v1.json"


def test_exact_clopper_pearson_matches_scipy_beta_and_fail_closed_small_n():
    for n in (10, 53, 200, 1000):
        for k in (0, 1, 5, n // 2, n):
            if k <= n:
                got = clopper_pearson_upper_bound(k, n, 0.05)
                exp = 1.0 if k == n else float(scipy_beta.ppf(0.95, k + 1, n - k))
                assert math.isclose(got, exp, rel_tol=1e-11, abs_tol=1e-12)
    # n=10, k=0 -> U_CP(0, 10; 0.05) = 0.25886 > alpha=0.10 -> MUST NOT certify!
    uncert = build_frozen_cascade_contract(
        contract_id="c-small", domain_tag="test", target_risk_alpha=0.10, confidence_delta=0.05,
        min_coverage=0.30, fast_accept_uncertainty_tau=0.2, slow_disagreement_abstain_tau=0.1,
        calibration_n=10, calibration_accepted_n=10, calibration_errors_k=0,
    )
    assert uncert.risk_bound_certified is False
    r = decide_universal_cascade_single(uncert, item_id="x1", fast_score=0.5, fast_uncertainty=0.01, compact_digest=True)
    assert r["decision"] == "ABSTAIN"
    assert r["reason_code"] == "INSUFFICIENT_CALIBRATION_SAMPLE_FOR_RISK_BOUND"
    assert r["claim_authorized"] is False
    assert len(r["compact_agent_digest"].split()) < 40


def test_conformal_bound_neyman_pearson_calibration_and_anytime_e_process():
    assert math.isclose(conformal_risk_upper_bound([0.0] * 19, bound_b=1.0), 1.0 / 20.0)
    cal = [
        {"fast_uncertainty": 0.05 + 0.001 * (i % 10), "fast_severe_error": False, "slow_severe_error": False, "slow_fast_disagreement": 0.01}
        for i in range(80)
    ] + [
        {"fast_uncertainty": 0.80 + 0.001 * i, "fast_severe_error": True, "slow_severe_error": False, "slow_fast_disagreement": 0.02}
        for i in range(20)
    ]
    # At alpha=0.10, U_CP(4, 100; 0.05)=0.09026 <= 0.10 < U_CP(5, 100; 0.05)=0.10230 -> exact NP optimum tau=0.803!
    np_contract = calibrate_neyman_pearson_cascade(
        cal, target_risk_alpha=0.10, confidence_delta=0.05, fast_cost_unit=1.0, slow_cost_unit=8.0
    )
    assert np_contract.risk_bound_certified is True
    assert math.isclose(np_contract.fast_accept_uncertainty_tau, 0.803, abs_tol=1e-9)
    assert np_contract.calibration_errors_k == 4

    # At tighter alpha=0.04, U_CP(0, 80; 0.05)=0.03677 <= 0.04 < U_CP(1, 81; 0.05)=0.05725 -> exact zero-error tau=0.059!
    np_tight = calibrate_neyman_pearson_cascade(
        cal, target_risk_alpha=0.04, confidence_delta=0.05, fast_cost_unit=1.0, slow_cost_unit=8.0
    )
    assert np_tight.risk_bound_certified is True
    assert math.isclose(np_tight.fast_accept_uncertainty_tau, 0.059, abs_tol=1e-9)
    assert np_tight.calibration_errors_k == 0

    m_ok = SequentialRiskMartingale(target_risk_alpha=0.10, confidence_delta=0.05)
    for _ in range(50):
        st = m_ok.update(0.0)
    assert st["drift_alarm_triggered"] is False

    m_bad = SequentialRiskMartingale(target_risk_alpha=0.05, confidence_delta=0.05)
    triggered = False
    for _ in range(40):
        if m_bad.update(1.0)["drift_alarm_triggered"]:
            triggered = True
            break
    assert triggered is True


def test_numpy_and_stdlib_batch_parity_all_abstain_and_peak_latency_targets():
    c = load_frozen_cascade_contract(CONTRACT_0222)
    assert c.risk_bound_certified is True

    # Warmup & measure single-op stdlib latency (< 50 us target)
    for _ in range(50):
        decide_universal_cascade_single(c, item_id="w", fast_score=0.3, fast_uncertainty=0.1)
    t0 = time.perf_counter()
    for _ in range(1000):
        decide_universal_cascade_single(c, item_id="w", fast_score=0.3, fast_uncertainty=0.1)
    single_us = (time.perf_counter() - t0) * 1e6 / 1000.0
    assert single_us < 50.0, f"Single latency {single_us:.2f} us exceeded 50 us"

    # Build 10,000-item batch & verify parity + < 50 ms target
    batch_10k = [
        {
            "item_id": f"id-{i:05d}",
            "fast_score": 0.25 + (i % 5) * 0.02,
            "fast_uncertainty": (i % 100) / 200.0,
            "slow_score": (0.26 + (i % 5) * 0.02) if (i % 4 == 0) else None,
        }
        for i in range(10000)
    ]
    t_np = time.perf_counter()
    res_np = decide_universal_cascade_batch(c, batch_10k, summary_only=True)
    np_ms = (time.perf_counter() - t_np) * 1e3

    t_py = time.perf_counter()
    res_py = decide_universal_cascade_batch(c, batch_10k, summary_only=True, force_stdlib=True)
    py_ms = (time.perf_counter() - t_py) * 1e3

    assert np_ms < 50.0, f"NumPy 10k batch {np_ms:.2f} ms exceeded 50 ms"
    assert py_ms < 50.0, f"Stdlib 10k batch {py_ms:.2f} ms exceeded 50 ms"
    for k in ("accept_fast_count", "accept_slow_count", "escalate_to_slow_count", "abstain_count", "cost_units_billed"):
        assert res_np[k] == res_py[k]

    # All-abstain 0 coverage -> UNDEFINED_NOT_ZERO
    bad_items = [{"item_id": "b1", "fast_score": 0.1, "fast_uncertainty": 0.01, "fast_valid": False}]
    res_zero = decide_universal_cascade_batch(c, bad_items)
    assert res_zero["all_abstain_failure"] is True
    assert res_zero["risk_guarantee_status"] == "UNDEFINED_NOT_ZERO"


def test_cli_cascade_gate_and_optin_mcp_preserve_default_six_tools(tmp_path: Path):
    ev = tmp_path / "ev.jsonl"
    ev.write_text("", encoding="utf-8")
    assert len(list_tool_specs()) == 6
    assert len(asyncio.run(create_mcp_server(ev).list_tools())) == 6

    srv = create_mcp_server(ev, universal_cascade_contract_json=CONTRACT_0222)
    tools = asyncio.run(srv.list_tools())
    assert len(tools) == 7
    assert any(t.name == "evaluate_universal_cascade_gate" for t in tools)

    mcp_res = asyncio.run(
        srv.call_tool(
            "evaluate_universal_cascade_gate",
            {
                "candidates": [
                    {"item_id": "m1", "fast_score": 0.31, "fast_uncertainty": 0.10},
                    {"item_id": "m2", "fast_score": 0.40, "fast_uncertainty": 0.60},
                ]
            },
        )
    )
    payload = json.loads(mcp_res.content[0].text)
    assert payload["accept_fast_count"] == 1
    assert payload["escalate_to_slow_count"] == 1
    assert payload["claim_authorized"] is False
    assert "RHOMBUS_GATE[" in payload["compact_agent_digest"]

    with pytest.raises(ToolError):
        asyncio.run(srv.call_tool("evaluate_universal_cascade_gate", {"candidates": [], "extra": 1}))

    in_f = tmp_path / "in.json"
    out_f = tmp_path / "out.json"
    in_f.write_text(json.dumps({"item_id": "cli-1", "fast_score": 0.42, "fast_uncertainty": 0.08}), encoding="utf-8")
    assert cli_main(["cascade-gate", "--contract", str(CONTRACT_0222), "--input", str(in_f), "--compact-digest", "--output", str(out_f)]) == 0
    cli_doc = json.loads(out_f.read_text("utf-8"))
    assert cli_doc["decision"] == "ACCEPT_FAST"
    assert callable(rhombus.decide_universal_cascade_single)



def test_safe_io_contract_tamper_and_nan_rejection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    bad_hash = json.loads(CONTRACT_0222.read_text("utf-8"))
    bad_hash["fast_accept_uncertainty_tau"] = 0.99
    bh_p = tmp_path / "tampered.json"
    bh_p.write_text(json.dumps(bad_hash), encoding="utf-8")
    with pytest.raises(ValueError, match="HASH_MISMATCH"):
        load_frozen_cascade_contract(bh_p)

    nan_p = tmp_path / "nan.json"
    nan_p.write_text('{"a": NaN}', encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite"):
        load_frozen_cascade_contract(nan_p)

    sym_p = tmp_path / "sym.json"
    sym_p.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(Path, "is_symlink", lambda self: self == sym_p)
    with pytest.raises(ValueError, match="symlink"):
        load_frozen_cascade_contract(sym_p)
