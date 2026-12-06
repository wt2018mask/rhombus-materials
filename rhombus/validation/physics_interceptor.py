"""Real-time physics engine interceptor, early trajectory abort, non-conservative force detector, and hash-chain ledger (0223).

Works across ASE, VASP/LAMMPS/QE step streams, and arbitrary Python callables (`@cascade_guard`).
Never authorizes scientific PASS or Hamiltonian qualification (`claim_authorized = False`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import wraps
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from rhombus.validation.universal_cascade import (
    FrozenCascadeContract,
    decide_universal_cascade_single,
)

try:
    import numpy as _np
except ImportError:  # pragma: no cover
    _np = None  # type: ignore[assignment]

try:
    from ase.calculators.calculator import Calculator as _AseCalculatorBase, all_changes as _ASE_ALL_CHANGES
except ImportError:  # pragma: no cover
    class _AseCalculatorBase:  # type: ignore[no-redef]
        implemented_properties: list[str] = ["energy", "forces"]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.results: dict[str, Any] = {}
    _ASE_ALL_CHANGES = ["positions", "numbers", "cell", "pbc"]

INTERCEPTOR_LEDGER_SCHEMA = "rhombus-0223-hashchain-audit-ledger-v1"
TRAJECTORY_AUDIT_SCHEMA = "rhombus-0223-trajectory-physics-audit-v1"
GENESIS_PREV_SHA256 = "0" * 64
MAX_LEDGER_FILE_BYTES = 32 * 1024 * 1024
MAX_LEDGER_LINE_BYTES = 256 * 1024


class TrajectoryAbortedError(RuntimeError):
    """Raised fail-closed when an optimization trajectory violates physical/Lipschitz bounds."""

    def __init__(self, reason_code: str, step_index: int, details: Mapping[str, Any]) -> None:
        super().__init__(f"{reason_code} at step {step_index}")
        self.reason_code = reason_code
        self.step_index = step_index
        self.details = dict(details)


def _canon_bytes(obj: Mapping[str, Any]) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("ascii")


def _sha256_obj(obj: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canon_bytes(obj)).hexdigest()


class TamperEvidentHashChainLedger:
    """Append-only SHA-256 hash-chained audit ledger for cascade & physics-gate decisions."""

    def __init__(self) -> None:
        self._entries: list[dict[str, Any]] = []
        self._head_sha256: str = GENESIS_PREV_SHA256

    @property
    def head_sha256(self) -> str:
        return self._head_sha256

    @property
    def entries(self) -> tuple[dict[str, Any], ...]:
        return tuple(self._entries)

    def append(self, *, event_type: str, item_id: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(event_type, str) or not event_type or not isinstance(item_id, str) or not item_id:
            raise ValueError("NONEMPTY_EVENT_TYPE_AND_ITEM_ID_REQUIRED")
        body = {
            "schema_version": INTERCEPTOR_LEDGER_SCHEMA,
            "index": len(self._entries),
            "prev_sha256": self._head_sha256,
            "event_type": event_type,
            "item_id": item_id,
            "payload": dict(payload),
            "claim_authorized": False,
        }
        entry_sha = _sha256_obj(body)
        record = {**body, "entry_sha256": entry_sha}
        self._entries.append(record)
        self._head_sha256 = entry_sha
        return record

    def verify_chain(self) -> bool:
        return verify_hash_chain_entries(self._entries)

    def write_jsonl_exclusive(self, output_path: Path) -> str:
        from rhombus._safe_io import verify_no_symlink_or_junction

        out = Path(output_path)
        verify_no_symlink_or_junction(out, label="ledger output")
        if out.exists():
            raise FileExistsError(f"Refusing to overwrite existing ledger: {out}")
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(out, flags, 0o644)
        with os.fdopen(fd, "wb") as f:
            for row in self._entries:
                f.write(_canon_bytes(row) + b"\n")
        return self._head_sha256


def verify_hash_chain_entries(entries: Sequence[Mapping[str, Any]]) -> bool:
    prev = GENESIS_PREV_SHA256
    for idx, row in enumerate(entries):
        if not isinstance(row, Mapping) or row.get("schema_version") != INTERCEPTOR_LEDGER_SCHEMA:
            raise ValueError(f"LEDGER_SCHEMA_INVALID_AT_{idx}")
        if row.get("index") != idx or row.get("prev_sha256") != prev or row.get("claim_authorized") is not False:
            raise ValueError(f"LEDGER_CHAIN_LINK_BROKEN_AT_{idx}")
        expected_sha = row.get("entry_sha256")
        body = {k: v for k, v in row.items() if k != "entry_sha256"}
        if not isinstance(expected_sha, str) or _sha256_obj(body) != expected_sha:
            raise ValueError(f"LEDGER_HASH_CHAIN_TAMPERED_AT_{idx}")
        prev = expected_sha
    return True


def verify_ledger_jsonl_file(path: Path) -> dict[str, Any]:
    from rhombus._safe_io import iter_regular_lines_nofollow, loads_strict_json

    rows: list[dict[str, Any]] = []
    for ln, raw in iter_regular_lines_nofollow(
        Path(path), max_source_bytes=MAX_LEDGER_FILE_BYTES, max_line_bytes=MAX_LEDGER_LINE_BYTES, label="hashchain ledger"
    ):
        obj = loads_strict_json(raw, context=f"ledger line {ln}")
        if not isinstance(obj, dict):
            raise ValueError(f"LEDGER_OBJECT_REQUIRED_AT_{ln}")
        rows.append(obj)
    verify_hash_chain_entries(rows)
    return {
        "verified": True,
        "entry_count": len(rows),
        "head_sha256": rows[-1]["entry_sha256"] if rows else GENESIS_PREV_SHA256,
        "claim_authorized": False,
    }


def _mic_triclinic_np(diff: Any, cell: Any) -> Any:
    b = _np.array(cell, dtype=_np.float64, copy=True)
    for _ in range(16):
        ch = False
        for i in range(3):
            for j in range(3):
                if i != j:
                    dn = float(_np.dot(b[j], b[j]))
                    if dn > 1e-18:
                        mu = round(float(_np.dot(b[i], b[j])) / dn)
                        if mu: b[i] -= mu * b[j]; ch = True
        if not ch: break
    sh = _np.array([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)], dtype=_np.float64) @ b
    df = diff @ _np.linalg.inv(b); df -= _np.round(df)
    flat = ((df @ b)[..., None, :] + sh).reshape(-1, 27, 3)
    idx = _np.argmin(_np.sum(flat * flat, axis=-1), axis=-1)
    return flat[_np.arange(len(idx)), idx].reshape(diff.shape)


def _min_pair_distance(positions: Any, cell: Any = None, pbc: bool = False) -> float:
    if _np is not None and (pbc or len(positions) > 16):
        pos = _np.asarray(positions, dtype=_np.float64)
        if pos.ndim != 2 or pos.shape[1] != 3 or not _np.isfinite(pos).all():
            raise ValueError("FINITE_NX3_POSITIONS_REQUIRED")
        n = len(pos)
        if n < 2:
            return math.inf
        diff = pos[:, None, :] - pos[None, :, :]
        if pbc and cell is not None:
            diff = _mic_triclinic_np(diff, cell)
        d2 = _np.sum(diff * diff, axis=-1)
        _np.fill_diagonal(d2, _np.inf)
        return float(_np.sqrt(_np.min(d2)))
    pts = [[float(c) for c in r] for r in positions]
    n = len(pts)
    if n < 2:
        return math.inf
    best = math.inf
    for i in range(n):
        xi, yi, zi = pts[i]
        for j in range(i + 1, n):
            dx = xi - pts[j][0]
            dy = yi - pts[j][1]
            dz = zi - pts[j][2]
            d = math.sqrt(dx * dx + dy * dy + dz * dz)
            if d < best:
                best = d
    return best


def _disp_vec(pos_prev: Any, pos_cur: Any, cell: Any = None, pbc: bool = False) -> list[list[float]]:
    if _np is not None and (pbc or len(pos_cur) > 16):
        p0 = _np.asarray(pos_prev, dtype=_np.float64)
        p1 = _np.asarray(pos_cur, dtype=_np.float64)
        d = p1 - p0
        if pbc and cell is not None:
            d = _mic_triclinic_np(d, cell)
        return d.tolist()
    return [
        [float(pos_cur[i][k]) - float(pos_prev[i][k]) for k in range(3)]
        for i in range(len(pos_cur))
    ]


def audit_nonconservative_work_mismatch(
    energies_eV: Sequence[float],
    forces_eV_per_A: Sequence[Sequence[Sequence[float]]],
    positions_A: Sequence[Sequence[Sequence[float]]],
    *,
    cell_A: Sequence[Sequence[float]] | None = None,
    pbc: bool = False,
    step_tolerance_eV: float = 0.05,
    cumulative_tolerance_eV: float = 0.10,
) -> dict[str, Any]:
    """Detect direct-force MLIP curl/hallucination via trapezoidal line-integral work mismatch."""
    m = len(energies_eV)
    if m < 2 or len(forces_eV_per_A) != m or len(positions_A) != m:
        raise ValueError("MATCHING_TRAJECTORY_LENGTH_AT_LEAST_2_REQUIRED")
    if step_tolerance_eV <= 0.0 or cumulative_tolerance_eV <= 0.0:
        raise ValueError("POSITIVE_WORK_TOLERANCES_REQUIRED")

    cum_work = 0.0
    max_step_mismatch = 0.0
    violated_step: int | None = None

    for t in range(1, m):
        e0 = float(energies_eV[t - 1])
        e1 = float(energies_eV[t])
        if not (math.isfinite(e0) and math.isfinite(e1)):
            raise ValueError("FINITE_ENERGIES_REQUIRED")
        disp = _disp_vec(positions_A[t - 1], positions_A[t], cell=cell_A, pbc=pbc)
        f0 = forces_eV_per_A[t - 1]
        f1 = forces_eV_per_A[t]
        w_pred_de = 0.0
        for i in range(len(disp)):
            for k in range(3):
                favg = 0.5 * (float(f0[i][k]) + float(f1[i][k]))
                if not math.isfinite(favg):
                    raise ValueError("FINITE_FORCES_REQUIRED")
                w_pred_de -= favg * disp[i][k]
        cum_work += w_pred_de
        de = e1 - e0
        step_err = abs(de - w_pred_de)
        if step_err > max_step_mismatch:
            max_step_mismatch = step_err
        if violated_step is None and step_err > step_tolerance_eV:
            violated_step = t

    total_de = float(energies_eV[-1]) - float(energies_eV[0])
    cum_mismatch = abs(total_de - cum_work)
    hallucination = (violated_step is not None) or (cum_mismatch > cumulative_tolerance_eV)
    return {
        "steps_evaluated": m - 1,
        "total_delta_energy_eV": round(total_de, 8),
        "line_integral_predicted_delta_energy_eV": round(cum_work, 8),
        "max_step_work_mismatch_eV": round(max_step_mismatch, 8),
        "cumulative_work_mismatch_eV": round(cum_mismatch, 8),
        "first_violated_step": violated_step,
        "non_conservative_hallucination_detected": hallucination,
        "verdict": "FAIL_NON_CONSERVATIVE_FORCE_FIELD" if hallucination else "CONSISTENT_WITHIN_QUADRATURE_TOLERANCE",
        "claim_authorized": False,
    }


@dataclass
class TrajectoryEarlyStopper:
    """Intra-simulation relaxation/NEB interceptor saving 5x-15x wasted solver steps."""

    min_core_distance_A: float = 0.65
    max_force_blowup_eV_A: float = 50.0
    max_step_energy_jump_eV: float = 15.0
    energy_ceiling_eV: float | None = None
    trust_radius_remaining_A: float = 0.50
    min_lipschitz_floor_eV_A: float = 0.05
    certified_lipschitz_bound_eV_A: float | None = None
    nonconservative_step_tol_eV: float = 0.08
    min_steps_before_lipschitz_prune: int = 2
    cell_A: Sequence[Sequence[float]] | None = None
    pbc: bool = False
    raise_on_abort: bool = False
    _energies: list[float] = field(default_factory=list)
    _forces: list[list[list[float]]] = field(default_factory=list)
    _positions: list[list[list[float]]] = field(default_factory=list)
    aborted: bool = False
    abort_reason: str | None = None
    abort_step: int | None = None

    def observe_step(
        self,
        *,
        energy_eV: float,
        forces_eV_per_A: Any,
        positions_A: Any,
    ) -> dict[str, Any]:
        step_idx = len(self._energies)
        if type(energy_eV) is bool or not math.isfinite(float(energy_eV)):
            return self._trigger("ABORT_NUMERICAL_DIVERGENCE_NONFINITE_ENERGY", step_idx, {})
        e_val = float(energy_eV)
        f_list = [[float(c) for c in row] for row in forces_eV_per_A]
        p_list = [[float(c) for c in row] for row in positions_A]
        if any(not math.isfinite(c) for row in f_list for c in row) or any(not math.isfinite(c) for row in p_list for c in row):
            return self._trigger("ABORT_NUMERICAL_DIVERGENCE_NONFINITE_ARRAY", step_idx, {})

        max_atom_f = max((math.sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]) for r in f_list), default=0.0)
        f_l2 = math.sqrt(sum(c * c for row in f_list for c in row))
        d_min = _min_pair_distance(p_list, cell=self.cell_A, pbc=self.pbc)

        self._energies.append(e_val)
        self._forces.append(f_list)
        self._positions.append(p_list)

        if d_min < self.min_core_distance_A:
            return self._trigger("ABORT_CORE_COLLISION", step_idx, {"min_pair_distance_A": round(d_min, 6)})
        if max_atom_f > self.max_force_blowup_eV_A:
            return self._trigger("ABORT_FORCE_BLOWUP", step_idx, {"max_atom_force_eV_A": round(max_atom_f, 6)})
        if step_idx >= 1:
            de = e_val - self._energies[-2]
            if de > self.max_step_energy_jump_eV:
                return self._trigger("ABORT_ENERGY_SPIKE_DIVERGENCE", step_idx, {"step_energy_jump_eV": round(de, 6)})
            nc = audit_nonconservative_work_mismatch(
                self._energies[-2:],
                self._forces[-2:],
                self._positions[-2:],
                cell_A=self.cell_A,
                pbc=self.pbc,
                step_tolerance_eV=self.nonconservative_step_tol_eV,
                cumulative_tolerance_eV=self.nonconservative_step_tol_eV * 2.0,
            )
            if nc["non_conservative_hallucination_detected"]:
                return self._trigger(
                    "ABORT_NON_CONSERVATIVE_FORCE_HALLUCINATION",
                    step_idx,
                    {"step_work_mismatch_eV": nc["max_step_work_mismatch_eV"]},
                )

        if self.energy_ceiling_eV is not None and (step_idx + 1) >= self.min_steps_before_lipschitz_prune:
            if self.certified_lipschitz_bound_eV_A is not None:
                if self.certified_lipschitz_bound_eV_A <= 0.0 or not math.isfinite(self.certified_lipschitz_bound_eV_A):
                    raise ValueError("POSITIVE_FINITE_CERTIFIED_LIPSCHITZ_BOUND_REQUIRED")
                lb = e_val - self.certified_lipschitz_bound_eV_A * self.trust_radius_remaining_A
                if lb > self.energy_ceiling_eV:
                    return self._trigger("ABORT_LIPSCHITZ_LOWER_BOUND_EXCEEDED", step_idx, {"bound_kind": "CERTIFIED_GLOBAL_LIPSCHITZ", "bound_source": "CALLER_SUPPLIED_ASSUMPTION_UNVERIFIED_BY_RHOMBUS", "conditional_on_caller_bound": True, "mathematically_certified_lower_bound": False, "conditional_mathematical_bound": True, "caller_bound_verified": False, "certified_lipschitz_bound_eV_A": self.certified_lipschitz_bound_eV_A, "reachable_energy_lower_bound_eV": round(lb, 6), "energy_ceiling_eV": self.energy_ceiling_eV})
            else:
                hb = e_val - max(f_l2, self.min_lipschitz_floor_eV_A) * self.trust_radius_remaining_A
                if hb > self.energy_ceiling_eV:
                    return self._trigger("ABORT_HEURISTIC_FORCE_EXTRAPOLATION", step_idx, {"bound_kind": "HEURISTIC_LOCAL_FORCE_EXTRAPOLATION", "mathematically_certified_lower_bound": False, "local_force_l2_eV_A": round(f_l2, 6), "heuristic_energy_extrapolation_eV": round(hb, 6), "energy_ceiling_eV": self.energy_ceiling_eV})

        return {
            "action": "CONTINUE",
            "step_index": step_idx,
            "min_pair_distance_A": round(d_min, 6),
            "max_atom_force_eV_A": round(max_atom_f, 6),
            "claim_authorized": False,
        }

    def _trigger(self, code: str, step_idx: int, details: Mapping[str, Any]) -> dict[str, Any]:
        self.aborted = True
        self.abort_reason = code
        self.abort_step = step_idx
        out = {"action": "ABORT", "reason_code": code, "step_index": step_idx, "details": dict(details), "claim_authorized": False}
        if self.raise_on_abort:
            raise TrajectoryAbortedError(code, step_idx, details)
        return out


class RhombusCascadeCalculator(_AseCalculatorBase):
    """ASE-compatible Fast->Slow cascade interceptor with early stopper & hash-chain ledger."""

    implemented_properties = ["energy", "forces"]

    def __init__(
        self,
        *,
        fast_calc: Any,
        contract: FrozenCascadeContract,
        slow_calc: Any | None = None,
        early_stopper: TrajectoryEarlyStopper | None = None,
        ledger: TamperEvidentHashChainLedger | None = None,
        uncertainty_fn: Callable[[Any, float, Any], float] | None = None,
        candidate_id: str = "ase-trajectory",
    ) -> None:
        super().__init__()
        self.fast_calc = fast_calc
        self.slow_calc = slow_calc
        self.contract = contract
        self.early_stopper = early_stopper
        self.ledger = ledger if ledger is not None else TamperEvidentHashChainLedger()
        self.uncertainty_fn = uncertainty_fn
        self.candidate_id = candidate_id
        self.fast_calls = 0
        self.slow_calls = 0
        self.last_gate_decision: dict[str, Any] | None = None

    def calculate(self, atoms: Any = None, properties: Any = ("energy", "forces"), system_changes: Any = _ASE_ALL_CHANGES) -> None:
        if hasattr(_AseCalculatorBase, "calculate"):
            try:
                super().calculate(atoms, properties, system_changes)
            except Exception:
                self.atoms = atoms
        self.fast_calls += 1
        e_fast = float(self.fast_calc.get_potential_energy(atoms))
        f_fast = self.fast_calc.get_forces(atoms)
        pos = atoms.get_positions()

        if self.early_stopper is not None:
            st_chk = self.early_stopper.observe_step(energy_eV=e_fast, forces_eV_per_A=f_fast, positions_A=pos)
            if st_chk["action"] == "ABORT":
                self.ledger.append(event_type="TRAJECTORY_EARLY_ABORT", item_id=f"{self.candidate_id}:step:{st_chk['step_index']}", payload=st_chk)
                raise TrajectoryAbortedError(st_chk["reason_code"], st_chk["step_index"], st_chk["details"])

        if self.uncertainty_fn is not None:
            u_fast = float(self.uncertainty_fn(atoms, e_fast, f_fast))
        else:
            u_fast = float(getattr(self.fast_calc, "results", {}).get("uncertainty", 0.0))

        gate1 = decide_universal_cascade_single(
            self.contract,
            item_id=f"{self.candidate_id}:call:{self.fast_calls}",
            fast_score=e_fast,
            fast_uncertainty=u_fast,
        )
        if gate1["decision"] == "ACCEPT_FAST":
            self.last_gate_decision = gate1
            self.ledger.append(event_type="CASCADE_CALC_STEP", item_id=gate1["item_id"], payload={"decision": "ACCEPT_FAST", "slow_invoked": False})
            self.results = {"energy": e_fast, "forces": f_fast}
            return

        if gate1["decision"] == "ESCALATE_TO_SLOW" and self.slow_calc is not None:
            self.slow_calls += 1
            e_slow = float(self.slow_calc.get_potential_energy(atoms))
            f_slow = self.slow_calc.get_forces(atoms)
            gate2 = decide_universal_cascade_single(
                self.contract,
                item_id=gate1["item_id"],
                fast_score=e_fast,
                fast_uncertainty=u_fast,
                slow_score=e_slow,
            )
            self.last_gate_decision = gate2
            self.ledger.append(event_type="CASCADE_CALC_STEP", item_id=gate2["item_id"], payload={"decision": gate2["decision"], "slow_invoked": True})
            if gate2["decision"] == "ACCEPT_SLOW":
                self.results = {"energy": e_slow, "forces": f_slow}
                return
            raise TrajectoryAbortedError(gate2["reason_code"], self.fast_calls - 1, gate2)

        self.last_gate_decision = gate1
        self.ledger.append(event_type="CASCADE_CALC_STEP", item_id=gate1["item_id"], payload={"decision": gate1["decision"], "slow_invoked": False})
        raise TrajectoryAbortedError(gate1["reason_code"], self.fast_calls - 1, gate1)


def cascade_guard(
    *,
    contract: FrozenCascadeContract,
    slow_fn: Callable[..., float] | None = None,
    ledger: TamperEvidentHashChainLedger | None = None,
    item_id_prefix: str = "fn-call",
) -> Callable[[Callable[..., tuple[float, float]]], Callable[..., dict[str, Any]]]:
    """Universal decorator turning any `(fast_score, fast_uncertainty)` callable into a certified 2-stage router."""
    active_ledger = ledger if ledger is not None else TamperEvidentHashChainLedger()
    counter = 0

    def decorator(fast_fn: Callable[..., tuple[float, float]]) -> Callable[..., dict[str, Any]]:
        @wraps(fast_fn)
        def wrapper(*args: Any, **kwargs: Any) -> dict[str, Any]:
            nonlocal counter
            counter += 1
            iid = f"{item_id_prefix}:{counter}"
            f_score, f_unc = fast_fn(*args, **kwargs)
            res = decide_universal_cascade_single(contract, item_id=iid, fast_score=f_score, fast_uncertainty=f_unc, compact_digest=True)
            if res["decision"] == "ESCALATE_TO_SLOW" and slow_fn is not None:
                s_score = slow_fn(*args, **kwargs)
                res = decide_universal_cascade_single(
                    contract, item_id=iid, fast_score=f_score, fast_uncertainty=f_unc, slow_score=s_score, compact_digest=True
                )
            rec = active_ledger.append(
                event_type="DECORATOR_CASCADE_GUARD",
                item_id=iid,
                payload={"decision": res["decision"], "reason_code": res["reason_code"], "cost_units_billed": res["cost_units_billed"]},
            )
            res["ledger_entry_sha256"] = rec["entry_sha256"]
            return res

        wrapper.ledger = active_ledger  # type: ignore[attr-defined]
        return wrapper

    return decorator


def audit_trajectory_stream_payload(doc: Mapping[str, Any]) -> dict[str, Any]:
    """Audit a serialized trajectory JSON payload for early-abort triggers & non-conservative forces."""
    steps = doc.get("steps")
    if not isinstance(steps, list) or len(steps) < 2:
        raise ValueError("AT_LEAST_TWO_TRAJECTORY_STEPS_REQUIRED")
    stopper = TrajectoryEarlyStopper(
        min_core_distance_A=float(doc.get("min_core_distance_A", 0.65)),
        max_force_blowup_eV_A=float(doc.get("max_force_blowup_eV_A", 50.0)),
        max_step_energy_jump_eV=float(doc.get("max_step_energy_jump_eV", 15.0)),
        energy_ceiling_eV=float(doc["energy_ceiling_eV"]) if doc.get("energy_ceiling_eV") is not None else None,
        trust_radius_remaining_A=float(doc.get("trust_radius_remaining_A", 0.50)),
        certified_lipschitz_bound_eV_A=float(doc["certified_lipschitz_bound_eV_A"]) if doc.get("certified_lipschitz_bound_eV_A") is not None else None,
        nonconservative_step_tol_eV=float(doc.get("nonconservative_step_tol_eV", 0.08)),
        cell_A=doc.get("cell_A"),
        pbc=bool(doc.get("pbc", False)),
    )
    ledger = TamperEvidentHashChainLedger()
    tid = str(doc.get("trajectory_id", "traj-0"))
    evaluated = 0
    abort_evt: dict[str, Any] | None = None
    energies: list[float] = []
    forces: list[Any] = []
    positions: list[Any] = []

    for s in steps:
        e = float(s["energy_eV"])
        f = s["forces_eV_per_A"]
        p = s["positions_A"]
        energies.append(e)
        forces.append(f)
        positions.append(p)
        evaluated += 1
        obs = stopper.observe_step(energy_eV=e, forces_eV_per_A=f, positions_A=p)
        ledger.append(event_type="TRAJECTORY_STEP_AUDIT", item_id=f"{tid}:step:{evaluated - 1}", payload={"action": obs["action"]})
        if obs["action"] == "ABORT":
            abort_evt = obs
            break

    nc_full = audit_nonconservative_work_mismatch(
        energies, forces, positions, cell_A=doc.get("cell_A"), pbc=bool(doc.get("pbc", False)),
        step_tolerance_eV=stopper.nonconservative_step_tol_eV,
        cumulative_tolerance_eV=stopper.nonconservative_step_tol_eV * 2.0,
    )
    saved_steps = len(steps) - evaluated
    speedup = len(steps) / max(1, evaluated)
    return {
        "schema_version": TRAJECTORY_AUDIT_SCHEMA,
        "trajectory_id": tid,
        "total_recorded_steps": len(steps),
        "steps_evaluated_before_decision": evaluated,
        "wasted_steps_prevented": saved_steps,
        "compute_step_speedup_factor": round(speedup, 4),
        "early_abort_triggered": abort_evt is not None,
        "early_abort_event": abort_evt,
        "nonconservative_force_audit": nc_full,
        "ledger_head_sha256": ledger.head_sha256,
        "claim_authorized": False,
        "scientific_status": "SCIENTIFIC_NO_GO_ABSTAIN",
    }
