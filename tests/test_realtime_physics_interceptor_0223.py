"""Tests & speedup benchmarks for 0223 real-time physics interceptor, non-conservative force gate & hash-chain ledger."""
from __future__ import annotations

import json
from pathlib import Path

from ase import Atoms
from ase.optimize import BFGS
import numpy as np
import pytest

import rhombus
from rhombus.cli import main as cli_main
from rhombus.validation.physics_interceptor import (
    RhombusCascadeCalculator,
    TamperEvidentHashChainLedger,
    TrajectoryAbortedError,
    TrajectoryEarlyStopper,
    audit_nonconservative_work_mismatch,
    audit_trajectory_stream_payload,
    cascade_guard,
    verify_ledger_jsonl_file,
)
from rhombus.validation.universal_cascade import load_frozen_cascade_contract

ROOT = Path(__file__).resolve().parents[1]
CONTRACT_0222 = ROOT / "data" / "development" / "universal_cascade_0222_default_contract_v1.json"


class _HarmonicCalc:
    def __init__(self, k: float = 2.0, e_offset: float = 0.0, unc: float = 0.05, curl_bias: float = 0.0):
        self.k = k
        self.e_offset = e_offset
        self.unc = unc
        self.curl_bias = curl_bias
        self.calls = 0
        self.results: dict = {}

    def _targets(self, n: int) -> np.ndarray:
        return np.array([[3.0 * i, 0.0, 0.0] for i in range(n)], dtype=float)

    def get_potential_energy(self, atoms: Atoms) -> float:
        self.calls += 1
        pos = atoms.get_positions()
        tgt = self._targets(len(pos))
        e = self.e_offset + 0.5 * self.k * float(np.sum((pos - tgt) ** 2))
        self.results = {"energy": e, "uncertainty": self.unc}
        return e

    def get_forces(self, atoms: Atoms) -> np.ndarray:
        pos = atoms.get_positions()
        tgt = self._targets(len(pos))
        f = -self.k * (pos - tgt)
        if self.curl_bias != 0.0:
            f = f + self.curl_bias
        return f


def test_early_stopper_achieves_20x_step_savings_on_infeasible_trajectory_and_catches_core_collision():
    steps = []
    for s in range(40):
        x = 0.80 * (0.92 ** s)
        e = 2.50 + 0.5 * x * x
        f = [[-x, 0.0, 0.0], [0.0, 0.0, 0.0]]
        pos = [[x, 0.0, 0.0], [3.0, 0.0, 0.0]]
        steps.append({"energy_eV": e, "forces_eV_per_A": f, "positions_A": pos})

    rep = audit_trajectory_stream_payload({
        "trajectory_id": "infeasible-barrier-relax",
        "energy_ceiling_eV": 0.80,
        "trust_radius_remaining_A": 0.40,
        "steps": steps,
    })
    assert rep["early_abort_triggered"] is True
    assert rep["early_abort_event"]["reason_code"] == "ABORT_HEURISTIC_FORCE_EXTRAPOLATION"
    assert rep["early_abort_event"]["details"]["mathematically_certified_lower_bound"] is False
    assert rep["steps_evaluated_before_decision"] == 2
    assert rep["compute_step_speedup_factor"] == 20.0
    assert rep["claim_authorized"] is False

    stopper = TrajectoryEarlyStopper(min_core_distance_A=0.65)
    obs = stopper.observe_step(
        energy_eV=-1.0,
        forces_eV_per_A=[[0.1, 0.0, 0.0], [-0.1, 0.0, 0.0]],
        positions_A=[[0.0, 0.0, 0.0], [0.42, 0.0, 0.0]],
    )
    assert obs["action"] == "ABORT"
    assert obs["reason_code"] == "ABORT_CORE_COLLISION"


def test_nonconservative_work_energy_line_integral_catches_direct_force_hallucination():
    xs = np.linspace(0.0, 1.0, 11)
    energies = [float(x * x) for x in xs]
    positions = [[[float(x), 0.0, 0.0]] for x in xs]
    cons_forces = [[[-2.0 * float(x), 0.0, 0.0]] for x in xs]
    ok = audit_nonconservative_work_mismatch(energies, cons_forces, positions, step_tolerance_eV=0.02, cumulative_tolerance_eV=0.02)
    assert ok["non_conservative_hallucination_detected"] is False

    bad_forces = [[[1.5, 0.0, 0.0]] for _ in xs]
    bad = audit_nonconservative_work_mismatch(energies, bad_forces, positions, step_tolerance_eV=0.05, cumulative_tolerance_eV=0.10)
    assert bad["non_conservative_hallucination_detected"] is True
    assert bad["verdict"] == "FAIL_NON_CONSERVATIVE_FORCE_FIELD"
    assert bad["first_violated_step"] == 1


def test_ase_cascade_calculator_bfgs_relaxation_decorator_and_tamper_evident_ledger(tmp_path: Path):
    contract = load_frozen_cascade_contract(CONTRACT_0222)
    ledger = TamperEvidentHashChainLedger()

    fast_ok = _HarmonicCalc(k=3.0, unc=0.05)
    slow_ref = _HarmonicCalc(k=3.0, unc=0.01)
    atoms = Atoms("Li2", positions=[[0.0, 0.0, 0.0], [2.8, 1.5, 1.5]])
    atoms.calc = RhombusCascadeCalculator(
        fast_calc=fast_ok, slow_calc=slow_ref, contract=contract,
        early_stopper=TrajectoryEarlyStopper(min_core_distance_A=0.60), ledger=ledger,
    )
    opt = BFGS(atoms, logfile=None)
    opt.run(fmax=0.05, steps=25)
    assert atoms.calc.fast_calls >= 2
    assert atoms.calc.slow_calls == 0

    fast_halluc = _HarmonicCalc(k=2.0, unc=0.05, curl_bias=4.0)
    atoms_bad = Atoms("Li2", positions=[[0.2, 0.2, 0.2], [2.9, 1.5, 1.5]])
    atoms_bad.calc = RhombusCascadeCalculator(
        fast_calc=fast_halluc, slow_calc=slow_ref, contract=contract,
        early_stopper=TrajectoryEarlyStopper(nonconservative_step_tol_eV=0.05), ledger=ledger,
    )
    with pytest.raises(TrajectoryAbortedError, match="NON_CONSERVATIVE_FORCE_HALLUCINATION"):
        BFGS(atoms_bad, logfile=None).run(fmax=0.01, steps=30)
    assert atoms_bad.calc.fast_calls <= 3

    @cascade_guard(contract=contract, slow_fn=lambda x: x + 0.02, ledger=ledger)
    def my_solver(x: float) -> tuple[float, float]:
        return (x, 0.05 if x < 1.0 else 0.60)

    r_fast = my_solver(0.4)
    r_slow = my_solver(2.0)
    assert r_fast["decision"] == "ACCEPT_FAST"
    assert r_slow["decision"] == "ACCEPT_SLOW"

    ledger_path = tmp_path / "audit_ledger.jsonl"
    head = ledger.write_jsonl_exclusive(ledger_path)
    ver = verify_ledger_jsonl_file(ledger_path)
    assert ver["verified"] is True and ver["head_sha256"] == head

    lines = ledger_path.read_text("utf-8").splitlines()
    tampered_row = json.loads(lines[0])
    tampered_row["payload"]["decision"] = "FORGED"
    tampered_path = tmp_path / "tampered_ledger.jsonl"
    tampered_path.write_text("\n".join([json.dumps(tampered_row), *lines[1:]]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="TAMPERED"):
        verify_ledger_jsonl_file(tampered_path)

    trj_in = tmp_path / "traj.json"
    trj_out = tmp_path / "traj_audit.json"
    trj_in.write_text(json.dumps({
        "trajectory_id": "cli-traj",
        "steps": [
            {"energy_eV": 0.0, "forces_eV_per_A": [[2.0, 0.0, 0.0]], "positions_A": [[0.0, 0.0, 0.0]]},
            {"energy_eV": 0.5, "forces_eV_per_A": [[2.0, 0.0, 0.0]], "positions_A": [[0.2, 0.0, 0.0]]},
        ],
    }), encoding="utf-8")
    assert cli_main(["audit-trajectory", str(trj_in), "--output", str(trj_out)]) == 0
    cli_rep = json.loads(trj_out.read_text("utf-8"))
    assert cli_rep["nonconservative_force_audit"]["non_conservative_hallucination_detected"] is True
    assert callable(rhombus.TrajectoryEarlyStopper)
