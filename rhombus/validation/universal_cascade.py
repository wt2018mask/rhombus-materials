"""Domain-general 2-stage Fast-to-Slow FinOps cascade engine with exact risk bounds (0222).

Pure Python 3.11 stdlib core (`< 50 us` single-item decision) with automatic
NumPy C-vectorized batch path (`< 50 ms` for 10,000 items; stdlib fallback also `< 50 ms`).
Operational routing NEVER authorizes scientific claims (`claim_authorized = False`).
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    import numpy as _np
except ImportError:  # pragma: no cover - exercised in stdlib-only CI
    _np = None  # type: ignore[assignment]

UNIVERSAL_CASCADE_CONTRACT_SCHEMA = "rhombus-0222-universal-cascade-contract-v1"
UNIVERSAL_CASCADE_RESULT_SCHEMA = "rhombus-0222-universal-cascade-result-v1"
MAX_CONTRACT_BYTES = 256 * 1024
MAX_BATCH_ITEMS = 100_000
_TINY = 1e-30


def _canonical_sha256(obj: Mapping[str, Any]) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("ascii")
    return hashlib.sha256(raw).hexdigest()


def _req_num(val: Any, name: str) -> float:
    if type(val) not in (int, float) or isinstance(val, bool) or not math.isfinite(val):
        raise ValueError(f"FINITE_FLOAT_REQUIRED:{name}")
    return float(val)


def _betacf(a: float, b: float, x: float) -> float:
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < _TINY:
        d = _TINY
    d = 1.0 / d
    h = d
    for m in range(1, 201):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < _TINY:
            d = _TINY
        c = 1.0 + aa / c
        if abs(c) < _TINY:
            c = _TINY
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < _TINY:
            d = _TINY
        c = 1.0 + aa / c
        if abs(c) < _TINY:
            c = _TINY
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) <= 3e-15:
            break
    return h


def regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    """Exact regularized incomplete beta I_x(a, b) via log-gamma + Lentz continued fraction."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    front = math.exp(a * math.log(x) + b * math.log1p(-x) - lbeta)
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def clopper_pearson_upper_bound(k_errors: int, n_samples: int, delta: float = 0.05) -> float:
    """One-sided (1 - delta) exact finite-sample Clopper-Pearson upper confidence bound."""
    if type(k_errors) is not int or type(n_samples) is not int or isinstance(k_errors, bool) or isinstance(n_samples, bool):
        raise ValueError("INTEGER_COUNTS_REQUIRED")
    if n_samples < 0 or k_errors < 0 or k_errors > n_samples:
        raise ValueError("INVALID_ERROR_OR_SAMPLE_COUNTS")
    d = _req_num(delta, "delta")
    if not 0.0 < d < 1.0:
        raise ValueError("DELTA_MUST_BE_IN_OPEN_0_1")
    if n_samples == 0 or k_errors == n_samples:
        return 1.0
    if k_errors == 0:
        return -math.expm1(math.log(d) / n_samples)
    target = 1.0 - d
    a = float(k_errors + 1)
    b = float(n_samples - k_errors)
    lo, hi = 0.0, 1.0
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        if regularized_incomplete_beta(a, b, mid) < target:
            lo = mid
        else:
            hi = mid
    return hi


def conformal_risk_upper_bound(losses: Sequence[float], *, bound_b: float = 1.0) -> float:
    """Finite-sample Conformal Risk Control expectation bound (sum(L_i) + B) / (n + 1)."""
    b = _req_num(bound_b, "bound_b")
    if b <= 0.0:
        raise ValueError("POSITIVE_LOSS_BOUND_REQUIRED")
    n = len(losses)
    if n == 0:
        return b
    tot = 0.0
    for x in losses:
        v = _req_num(x, "loss")
        if v < 0.0 or v > b + 1e-12:
            raise ValueError("LOSS_OUT_OF_BOUNDS")
        tot += v
    return (tot + b) / (n + 1.0)


@dataclass(slots=True)
class SequentialRiskMartingale:
    """Anytime-valid Ville betting + Hoeffding sub-Gaussian e-process monitor."""

    target_risk_alpha: float
    confidence_delta: float = 0.05
    bet_fraction: float = 0.5
    steps: int = 0
    cumulative_loss: float = 0.0
    log_betting_e: float = 0.0
    max_log_e: float = 0.0

    def __post_init__(self) -> None:
        a = _req_num(self.target_risk_alpha, "target_risk_alpha")
        d = _req_num(self.confidence_delta, "confidence_delta")
        bf = _req_num(self.bet_fraction, "bet_fraction")
        if not 0.0 < a < 1.0 or not 0.0 < d < 1.0 or not 0.0 < bf < 1.0:
            raise ValueError("INVALID_MARTINGALE_PARAMETERS")

    def update(self, loss: float) -> dict[str, Any]:
        val = _req_num(loss, "loss")
        if not 0.0 <= val <= 1.0:
            raise ValueError("BOUNDED_UNIT_LOSS_REQUIRED")
        lam = self.bet_fraction / (1.0 - self.target_risk_alpha)
        lam = min(lam, 0.95 / self.target_risk_alpha)
        factor = 1.0 + lam * (val - self.target_risk_alpha)
        self.steps += 1
        self.cumulative_loss += val
        self.log_betting_e += math.log(max(factor, _TINY))
        if self.log_betting_e > self.max_log_e:
            self.max_log_e = self.log_betting_e
        lam_h = min(1.0, math.sqrt(2.0 * math.log(1.0 / self.confidence_delta) / max(1, self.steps)))
        log_hoeff = lam_h * (self.cumulative_loss - self.steps * self.target_risk_alpha) - (self.steps * lam_h * lam_h / 8.0)
        if log_hoeff > self.max_log_e:
            self.max_log_e = log_hoeff
        thresh = -math.log(self.confidence_delta)
        alarm = self.max_log_e >= thresh
        e_val = math.exp(min(self.max_log_e, 700.0))
        return {
            "steps": self.steps,
            "empirical_loss_mean": round(self.cumulative_loss / self.steps, 6),
            "e_value": round(e_val, 6),
            "rejection_threshold": round(1.0 / self.confidence_delta, 6),
            "drift_alarm_triggered": alarm,
            "recommended_gate_state": "DRIFT_ALARM_ABSTAIN" if alarm else "NOMINAL",
        }


@dataclass(frozen=True, slots=True)
class FrozenCascadeContract:
    contract_id: str
    domain_tag: str
    target_risk_alpha: float
    confidence_delta: float
    min_coverage: float
    fast_cost_unit: float
    slow_cost_unit: float
    fast_accept_uncertainty_tau: float
    slow_disagreement_abstain_tau: float
    calibration_n: int
    calibration_accepted_n: int
    calibration_errors_k: int
    clopper_pearson_upper_risk: float
    conformal_upper_risk: float
    risk_bound_certified: bool
    contract_sha256: str

    def to_dict(self) -> dict[str, Any]:
        body = {
            "schema_version": UNIVERSAL_CASCADE_CONTRACT_SCHEMA,
            "contract_id": self.contract_id,
            "domain_tag": self.domain_tag,
            "target_risk_alpha": self.target_risk_alpha,
            "confidence_delta": self.confidence_delta,
            "min_coverage": self.min_coverage,
            "fast_cost_unit": self.fast_cost_unit,
            "slow_cost_unit": self.slow_cost_unit,
            "fast_accept_uncertainty_tau": self.fast_accept_uncertainty_tau,
            "slow_disagreement_abstain_tau": self.slow_disagreement_abstain_tau,
            "calibration_n": self.calibration_n,
            "calibration_accepted_n": self.calibration_accepted_n,
            "calibration_errors_k": self.calibration_errors_k,
            "clopper_pearson_upper_risk": round(self.clopper_pearson_upper_risk, 8),
            "conformal_upper_risk": round(self.conformal_upper_risk, 8),
            "risk_bound_certified": self.risk_bound_certified,
            "claim_authorized": False,
            "scientific_status": "SCIENTIFIC_NO_GO_ABSTAIN",
        }
        body["contract_canonical_sha256"] = _canonical_sha256(body)
        return body


def build_frozen_cascade_contract(
    *,
    contract_id: str,
    domain_tag: str,
    target_risk_alpha: float,
    confidence_delta: float = 0.05,
    min_coverage: float = 0.30,
    fast_cost_unit: float = 1.0,
    slow_cost_unit: float = 5.0,
    fast_accept_uncertainty_tau: float,
    slow_disagreement_abstain_tau: float,
    calibration_n: int,
    calibration_accepted_n: int,
    calibration_errors_k: int,
) -> FrozenCascadeContract:
    if not isinstance(contract_id, str) or not contract_id.strip() or not isinstance(domain_tag, str) or not domain_tag.strip():
        raise ValueError("NONEMPTY_CONTRACT_AND_DOMAIN_ID_REQUIRED")
    alpha = _req_num(target_risk_alpha, "target_risk_alpha")
    delta = _req_num(confidence_delta, "confidence_delta")
    mcov = _req_num(min_coverage, "min_coverage")
    cf = _req_num(fast_cost_unit, "fast_cost_unit")
    cs = _req_num(slow_cost_unit, "slow_cost_unit")
    u_tau = _req_num(fast_accept_uncertainty_tau, "fast_accept_uncertainty_tau")
    d_tau = _req_num(slow_disagreement_abstain_tau, "slow_disagreement_abstain_tau")
    if not (0.0 < alpha < 1.0 and 0.0 < delta < 1.0 and 0.0 <= mcov <= 1.0):
        raise ValueError("PROBABILITY_PARAMETERS_OUT_OF_BOUNDS")
    if cf <= 0.0 or cs < 0.0 or u_tau < 0.0 or d_tau < 0.0:
        raise ValueError("COSTS_AND_THRESHOLDS_MUST_BE_NONNEGATIVE")
    if any(type(x) is not int or isinstance(x, bool) for x in (calibration_n, calibration_accepted_n, calibration_errors_k)):
        raise ValueError("CALIBRATION_COUNTS_MUST_BE_INT")
    if not (0 <= calibration_errors_k <= calibration_accepted_n <= calibration_n):
        raise ValueError("INVALID_CALIBRATION_COUNT_HIERARCHY")

    cp_hi = clopper_pearson_upper_bound(calibration_errors_k, calibration_accepted_n, delta)
    crc_hi = (calibration_errors_k + 1.0) / (calibration_accepted_n + 1.0) if calibration_accepted_n > 0 else 1.0
    cov = (calibration_accepted_n / calibration_n) if calibration_n > 0 else 0.0
    certified = bool(calibration_accepted_n > 0 and cp_hi <= alpha and cov >= mcov)

    tmp = {
        "schema_version": UNIVERSAL_CASCADE_CONTRACT_SCHEMA,
        "contract_id": contract_id,
        "domain_tag": domain_tag,
        "target_risk_alpha": alpha,
        "confidence_delta": delta,
        "min_coverage": mcov,
        "fast_cost_unit": cf,
        "slow_cost_unit": cs,
        "fast_accept_uncertainty_tau": u_tau,
        "slow_disagreement_abstain_tau": d_tau,
        "calibration_n": calibration_n,
        "calibration_accepted_n": calibration_accepted_n,
        "calibration_errors_k": calibration_errors_k,
        "clopper_pearson_upper_risk": round(cp_hi, 8),
        "conformal_upper_risk": round(crc_hi, 8),
        "risk_bound_certified": certified,
        "claim_authorized": False,
        "scientific_status": "SCIENTIFIC_NO_GO_ABSTAIN",
    }
    sha = _canonical_sha256(tmp)
    return FrozenCascadeContract(
        contract_id=contract_id,
        domain_tag=domain_tag,
        target_risk_alpha=alpha,
        confidence_delta=delta,
        min_coverage=mcov,
        fast_cost_unit=cf,
        slow_cost_unit=cs,
        fast_accept_uncertainty_tau=u_tau,
        slow_disagreement_abstain_tau=d_tau,
        calibration_n=calibration_n,
        calibration_accepted_n=calibration_accepted_n,
        calibration_errors_k=calibration_errors_k,
        clopper_pearson_upper_risk=cp_hi,
        conformal_upper_risk=crc_hi,
        risk_bound_certified=certified,
        contract_sha256=sha,
    )


def load_frozen_cascade_contract(path: Path) -> FrozenCascadeContract:
    from rhombus._safe_io import loads_strict_json, read_regular_nofollow

    raw = read_regular_nofollow(Path(path), max_bytes=MAX_CONTRACT_BYTES, label="universal cascade contract")
    doc = loads_strict_json(raw, context="universal cascade contract")
    if not isinstance(doc, dict) or doc.get("schema_version") != UNIVERSAL_CASCADE_CONTRACT_SCHEMA:
        raise ValueError("INVALID_UNIVERSAL_CASCADE_CONTRACT_SCHEMA")
    expected_sha = doc.get("contract_canonical_sha256")
    body = {k: v for k, v in doc.items() if k != "contract_canonical_sha256"}
    if not isinstance(expected_sha, str) or _canonical_sha256(body) != expected_sha:
        raise ValueError("UNIVERSAL_CASCADE_CONTRACT_HASH_MISMATCH")
    built = build_frozen_cascade_contract(
        contract_id=doc["contract_id"],
        domain_tag=doc["domain_tag"],
        target_risk_alpha=doc["target_risk_alpha"],
        confidence_delta=doc["confidence_delta"],
        min_coverage=doc["min_coverage"],
        fast_cost_unit=doc["fast_cost_unit"],
        slow_cost_unit=doc["slow_cost_unit"],
        fast_accept_uncertainty_tau=doc["fast_accept_uncertainty_tau"],
        slow_disagreement_abstain_tau=doc["slow_disagreement_abstain_tau"],
        calibration_n=doc["calibration_n"],
        calibration_accepted_n=doc["calibration_accepted_n"],
        calibration_errors_k=doc["calibration_errors_k"],
    )
    if built.contract_sha256 != expected_sha:
        raise ValueError("UNIVERSAL_CASCADE_CONTRACT_RECOMPUTE_MISMATCH")
    return built


def calibrate_neyman_pearson_cascade(
    calibration_rows: Sequence[Mapping[str, Any]],
    *,
    contract_id: str = "NP-OPTIMAL-CASCADE-0222",
    domain_tag: str = "DOMAIN_GENERAL_FINOPS",
    target_risk_alpha: float = 0.15,
    confidence_delta: float = 0.05,
    min_coverage: float = 0.30,
    fast_cost_unit: float = 1.0,
    slow_cost_unit: float = 5.0,
    slow_disagreement_abstain_tau: float = 0.10,
) -> FrozenCascadeContract:
    """Find the minimum-expected-cost Stage-1 threshold subject to exact CP risk <= alpha."""
    if not isinstance(calibration_rows, Sequence) or len(calibration_rows) == 0:
        raise ValueError("NONEMPTY_CALIBRATION_ROWS_REQUIRED")
    n = len(calibration_rows)
    parsed = []
    uncs = set()
    for r in calibration_rows:
        u = _req_num(r["fast_uncertainty"], "fast_uncertainty")
        fe = bool(r["fast_severe_error"])
        se = bool(r.get("slow_severe_error", False))
        dis = _req_num(r.get("slow_fast_disagreement", 0.0), "slow_fast_disagreement")
        if u < 0.0 or dis < 0.0:
            raise ValueError("NEGATIVE_UNCERTAINTY_OR_DISAGREEMENT")
        uncs.add(u)
        parsed.append((u, fe, se, dis))

    candidates = sorted(uncs)
    candidates = [-1.0, *candidates]
    best_tuple: tuple[float, float, int, int] | None = None
    for tau in candidates:
        acc = 0
        errs = 0
        slow_calls = 0
        for u, fe, se, dis in parsed:
            if u <= tau:
                acc += 1
                if fe:
                    errs += 1
            else:
                slow_calls += 1
                if dis <= slow_disagreement_abstain_tau:
                    acc += 1
                    if se:
                        errs += 1
        if acc == 0 or (acc / n) < min_coverage:
            continue
        cp_hi = clopper_pearson_upper_bound(errs, acc, confidence_delta)
        if cp_hi <= target_risk_alpha:
            exp_cost = fast_cost_unit + slow_cost_unit * (slow_calls / n)
            cand = (exp_cost, -tau, acc, errs)
            if best_tuple is None or cand < best_tuple:
                best_tuple = cand

    if best_tuple is None:
        # Fail-closed uncertified contract (triggers ABSTAIN at runtime)
        acc_all = sum(1 for _, _, _, dis in parsed if dis <= slow_disagreement_abstain_tau)
        err_all = sum(1 for _, _, se, dis in parsed if dis <= slow_disagreement_abstain_tau and se)
        return build_frozen_cascade_contract(
            contract_id=contract_id,
            domain_tag=domain_tag,
            target_risk_alpha=target_risk_alpha,
            confidence_delta=confidence_delta,
            min_coverage=min_coverage,
            fast_cost_unit=fast_cost_unit,
            slow_cost_unit=slow_cost_unit,
            fast_accept_uncertainty_tau=0.0,
            slow_disagreement_abstain_tau=slow_disagreement_abstain_tau,
            calibration_n=n,
            calibration_accepted_n=acc_all,
            calibration_errors_k=err_all,
        )

    _, neg_tau, best_acc, best_errs = best_tuple
    return build_frozen_cascade_contract(
        contract_id=contract_id,
        domain_tag=domain_tag,
        target_risk_alpha=target_risk_alpha,
        confidence_delta=confidence_delta,
        min_coverage=min_coverage,
        fast_cost_unit=fast_cost_unit,
        slow_cost_unit=slow_cost_unit,
        fast_accept_uncertainty_tau=max(0.0, -neg_tau),
        slow_disagreement_abstain_tau=slow_disagreement_abstain_tau,
        calibration_n=n,
        calibration_accepted_n=best_acc,
        calibration_errors_k=best_errs,
    )


def build_compact_agent_digest(summary: Mapping[str, Any]) -> str:
    """Ultra-compact < 120-token actionable FinOps & counterfactual digest for AI agents."""
    st = summary.get("gate_status", "ABSTAIN")
    n = summary.get("total_items", 1)
    af = summary.get("accept_fast_count", 0)
    ac = summary.get("accept_slow_count", 0)
    esc = summary.get("escalate_to_slow_count", 0)
    ab = summary.get("abstain_count", 0)
    sav = summary.get("cost_savings_vs_always_slow_fraction", 0.0)
    cp = summary.get("contract_clopper_pearson_upper_risk", 1.0)
    u_tau = summary.get("fast_accept_uncertainty_tau", 0.0)
    hint = summary.get("counterfactual_hint", "RECALIBRATE_WITH_LARGER_N")
    return (
        f"RHOMBUS_GATE[{st}] n={n} fast_ok={af} slow_ok={ac} esc_slow={esc} abstain={ab} "
        f"saved={sav * 100.0:.1f}% U_CP<={cp:.4f} u_tau={u_tau:.4f} | NEXT:{hint} | claim_auth=False"
    )


def decide_universal_cascade_single(
    contract: FrozenCascadeContract,
    *,
    item_id: str,
    fast_score: float,
    fast_uncertainty: float,
    fast_valid: bool = True,
    slow_score: float | None = None,
    slow_valid: bool = True,
    compact_digest: bool = False,
) -> dict[str, Any]:
    """Sub-50us stdlib-only single-item 2-stage cascade runtime gate."""
    if type(item_id) is not str or not item_id:
        raise ValueError("NONEMPTY_ITEM_ID_REQUIRED")
    if type(fast_valid) is not bool or type(slow_valid) is not bool:
        raise ValueError("BOOLEAN_VALIDITY_FLAGS_REQUIRED")
    fs = float(fast_score)
    fu = float(fast_uncertainty)
    if type(fast_score) is bool or type(fast_uncertainty) is bool or not (math.isfinite(fs) and math.isfinite(fu)) or fu < 0.0:
        raise ValueError("INVALID_FAST_SCORE_OR_UNCERTAINTY")

    cf = contract.fast_cost_unit
    cs = contract.slow_cost_unit
    base_slow_cost = cs if cs > 0.0 else cf

    if not contract.risk_bound_certified:
        decision = "ABSTAIN"
        reason = "INSUFFICIENT_CALIBRATION_SAMPLE_FOR_RISK_BOUND"
        sel = None
        billed = cf
        hint = "SUPPLY_CERTIFIED_CALIBRATION_CONTRACT"
    elif not fast_valid:
        decision = "ABSTAIN"
        reason = "FAST_STAGE_NONCONVERGED_OR_INVALID"
        sel = None
        billed = cf
        hint = "INSPECT_FAST_SOLVER_FAILURE_OR_INPUT"
    elif fu <= contract.fast_accept_uncertainty_tau:
        decision = "ACCEPT_FAST"
        reason = "FAST_UNCERTAINTY_WITHIN_CERTIFIED_TAU"
        sel = fs
        billed = cf
        hint = "USE_FAST_OUTPUT_ZERO_SLOW_COST"
    elif slow_score is None:
        decision = "ESCALATE_TO_SLOW"
        reason = "FAST_UNCERTAINTY_EXCEEDS_TAU_INVOKE_SLOW"
        sel = None
        billed = cf
        delta_u = fu - contract.fast_accept_uncertainty_tau
        hint = f"RUN_STAGE2_SLOW(excess_u={delta_u:.4g})"
    else:
        if type(slow_score) is bool or not math.isfinite(slow_score):
            raise ValueError("INVALID_SLOW_SCORE")
        ss = float(slow_score)
        billed = cf + cs
        if not slow_valid:
            decision = "ABSTAIN"
            reason = "SLOW_STAGE_NONCONVERGED_OR_INVALID"
            sel = None
            hint = "DO_NOT_TRUST_FAILED_STAGE2"
        elif abs(ss - fs) > contract.slow_disagreement_abstain_tau:
            decision = "ABSTAIN"
            reason = "CROSS_STAGE_DISAGREEMENT_EXCEEDS_TAU"
            sel = None
            hint = f"ESCALATE_TO_PRIMARY_OR_HUMAN(|ds|={abs(ss - fs):.4g})"
        else:
            decision = "ACCEPT_SLOW"
            reason = "STAGE2_CONCORDANT_WITHIN_DISAGREEMENT_TAU"
            sel = ss
            hint = "USE_VERIFIED_STAGE2_OUTPUT"

    sav = 1.0 - (billed / base_slow_cost) if base_slow_cost > 0.0 else 0.0
    out: dict[str, Any] = {
        "schema_version": UNIVERSAL_CASCADE_RESULT_SCHEMA,
        "item_id": item_id,
        "decision": decision,
        "reason_code": reason,
        "selected_value": sel,
        "cost_units_billed": billed,
        "cost_savings_vs_always_slow_fraction": round(sav, 6),
        "contract_clopper_pearson_upper_risk": round(contract.clopper_pearson_upper_risk, 6),
        "contract_sha256": contract.contract_sha256,
        "claim_authorized": False,
        "scientific_verdict": "INDETERMINATE",
    }
    if compact_digest:
        out["compact_agent_digest"] = build_compact_agent_digest(
            {
                "gate_status": decision,
                "total_items": 1,
                "accept_fast_count": 1 if decision == "ACCEPT_FAST" else 0,
                "accept_slow_count": 1 if decision == "ACCEPT_SLOW" else 0,
                "escalate_to_slow_count": 1 if decision == "ESCALATE_TO_SLOW" else 0,
                "abstain_count": 1 if decision == "ABSTAIN" else 0,
                "cost_savings_vs_always_slow_fraction": sav,
                "contract_clopper_pearson_upper_risk": contract.clopper_pearson_upper_risk,
                "fast_accept_uncertainty_tau": contract.fast_accept_uncertainty_tau,
                "counterfactual_hint": hint,
            }
        )
    return out


def decide_universal_cascade_batch(
    contract: FrozenCascadeContract,
    items: Sequence[Mapping[str, Any]],
    *,
    summary_only: bool = False,
    compact_digest: bool = True,
    force_stdlib: bool = False,
) -> dict[str, Any]:
    """Batch 2-stage router (`< 50 ms` for 10,000 items in both NumPy and pure-stdlib modes)."""
    if not isinstance(items, Sequence) or isinstance(items, (str, bytes)):
        raise ValueError("ITEMS_SEQUENCE_REQUIRED")
    n = len(items)
    if not 1 <= n <= MAX_BATCH_ITEMS:
        raise ValueError("BATCH_SIZE_OUT_OF_BOUNDS")

    u_tau = contract.fast_accept_uncertainty_tau
    d_tau = contract.slow_disagreement_abstain_tau
    cf = contract.fast_cost_unit
    cs = contract.slow_cost_unit
    cert = contract.risk_bound_certified
    isnan = math.isnan
    isinf = math.isinf

    ids: list[str] = [None] * n  # type: ignore[list-item]
    fs_list: list[float] = [0.0] * n
    fu_list: list[float] = [0.0] * n
    fv_list: list[bool] = [True] * n
    has_slow_list: list[bool] = [False] * n
    ss_list: list[float] = [0.0] * n
    sv_list: list[bool] = [True] * n
    seen: set[str] = set()

    for i, raw in enumerate(items):
        if type(raw) is not dict and not isinstance(raw, Mapping):
            raise ValueError("ITEM_MAPPING_REQUIRED")
        iid = raw.get("item_id") or raw.get("candidate_id") or raw.get("pathway_key")
        if type(iid) is not str or not iid or iid in seen:
            raise ValueError(f"UNIQUE_NONEMPTY_ITEM_ID_REQUIRED:{iid}")
        seen.add(iid)
        ids[i] = iid

        f_s = raw["fast_score"]
        f_u = raw["fast_uncertainty"]
        if type(f_s) not in (int, float) or type(f_u) not in (int, float) or type(f_s) is bool or type(f_u) is bool:
            raise ValueError("NUMERIC_FAST_FIELDS_REQUIRED")
        fs_f = float(f_s)
        fu_f = float(f_u)
        if isnan(fs_f) or isinf(fs_f) or isnan(fu_f) or isinf(fu_f) or fu_f < 0.0:
            raise ValueError("FINITE_NONNEG_FAST_FIELDS_REQUIRED")
        fs_list[i] = fs_f
        fu_list[i] = fu_f

        fv = raw.get("fast_valid", True)
        if type(fv) is not bool:
            raise ValueError("BOOL_FAST_VALID_REQUIRED")
        fv_list[i] = fv

        s_s = raw.get("slow_score")
        if s_s is not None:
            if type(s_s) not in (int, float) or type(s_s) is bool:
                raise ValueError("NUMERIC_SLOW_SCORE_REQUIRED")
            ss_f = float(s_s)
            if isnan(ss_f) or isinf(ss_f):
                raise ValueError("FINITE_SLOW_SCORE_REQUIRED")
            has_slow_list[i] = True
            ss_list[i] = ss_f
            sv = raw.get("slow_valid", True)
            if type(sv) is not bool:
                raise ValueError("BOOL_SLOW_VALID_REQUIRED")
            sv_list[i] = sv

    use_np = (_np is not None) and (not force_stdlib) and (n >= 64)
    decisions: list[str]
    selected: list[float | None]

    if not cert:
        af_cnt = 0
        as_cnt = 0
        esc_cnt = 0
        ab_cnt = n
        billed_total = cf * n
        decisions = ["ABSTAIN"] * n
        selected = [None] * n
    elif use_np:
        assert _np is not None
        fs_a = _np.asarray(fs_list, dtype=_np.float64)
        fu_a = _np.asarray(fu_list, dtype=_np.float64)
        fv_a = _np.asarray(fv_list, dtype=_np.bool_)
        hs_a = _np.asarray(has_slow_list, dtype=_np.bool_)
        ss_a = _np.asarray(ss_list, dtype=_np.float64)
        sv_a = _np.asarray(sv_list, dtype=_np.bool_)

        m_fast_ok = fv_a & (fu_a <= u_tau)
        m_need_slow = fv_a & (~m_fast_ok)
        m_esc = m_need_slow & (~hs_a)
        m_has_s = m_need_slow & hs_a
        m_slow_ok = m_has_s & sv_a & (_np.abs(ss_a - fs_a) <= d_tau)

        af_cnt = int(_np.count_nonzero(m_fast_ok))
        esc_cnt = int(_np.count_nonzero(m_esc))
        as_cnt = int(_np.count_nonzero(m_slow_ok))
        invoked_slow_cnt = int(_np.count_nonzero(m_has_s))
        ab_cnt = n - af_cnt - esc_cnt - as_cnt
        billed_total = cf * n + cs * invoked_slow_cnt

        if not summary_only:
            code_arr = _np.zeros(n, dtype=_np.uint8)
            code_arr[m_fast_ok] = 1
            code_arr[m_esc] = 2
            code_arr[m_slow_ok] = 3
            lut = ("ABSTAIN", "ACCEPT_FAST", "ESCALATE_TO_SLOW", "ACCEPT_SLOW")
            codes_py = code_arr.tolist()
            decisions = [lut[c] for c in codes_py]
            selected = [
                fs_list[i] if c == 1 else (ss_list[i] if c == 3 else None)
                for i, c in enumerate(codes_py)
            ]
        else:
            decisions = []
            selected = []
    else:
        af_cnt = 0
        as_cnt = 0
        esc_cnt = 0
        ab_cnt = 0
        invoked_slow_cnt = 0
        decisions = [None] * n if not summary_only else []  # type: ignore[list-item]
        selected = [None] * n if not summary_only else []
        for i in range(n):
            if not fv_list[i]:
                ab_cnt += 1
                if not summary_only:
                    decisions[i] = "ABSTAIN"
            elif fu_list[i] <= u_tau:
                af_cnt += 1
                if not summary_only:
                    decisions[i] = "ACCEPT_FAST"
                    selected[i] = fs_list[i]
            elif not has_slow_list[i]:
                esc_cnt += 1
                if not summary_only:
                    decisions[i] = "ESCALATE_TO_SLOW"
            else:
                invoked_slow_cnt += 1
                if (not sv_list[i]) or abs(ss_list[i] - fs_list[i]) > d_tau:
                    ab_cnt += 1
                    if not summary_only:
                        decisions[i] = "ABSTAIN"
                else:
                    as_cnt += 1
                    if not summary_only:
                        decisions[i] = "ACCEPT_SLOW"
                        selected[i] = ss_list[i]
        billed_total = cf * n + cs * invoked_slow_cnt

    acc_total = af_cnt + as_cnt
    cov = acc_total / n
    always_slow = (cs if cs > 0.0 else cf) * n
    always_both = (cf + cs) * n
    sav_slow = 1.0 - (billed_total / always_slow) if always_slow > 0.0 else 0.0
    sav_both = 1.0 - (billed_total / always_both) if always_both > 0.0 else 0.0

    if not cert:
        gate_st = "ABSTAIN_UNCERTIFIED_CONTRACT"
        hint = "RECALIBRATE_WITH_LARGER_N_FOR_RISK_CEILING"
    elif acc_total == 0 and esc_cnt == 0:
        gate_st = "ALL_ABSTAIN_FAILURE"
        hint = "UNDEFINED_NOT_ZERO_DO_NOT_CLAIM_ZERO_RISK"
    elif esc_cnt > 0:
        gate_st = "SELECTIVE_ESCALATION_PENDING"
        hint = f"DISPATCH_SLOW_ONLY_ON_{esc_cnt}_ESCALATED_ITEMS"
    else:
        gate_st = "SELECTIVE_ROUTING_COMPLETE"
        hint = "ACCEPT_CERTIFIED_SUBSET_ABSTAIN_REST"

    res: dict[str, Any] = {
        "schema_version": UNIVERSAL_CASCADE_RESULT_SCHEMA,
        "engine_backend": "numpy_vectorized" if (cert and use_np) else "python_stdlib",
        "gate_status": gate_st,
        "total_items": n,
        "accept_fast_count": af_cnt,
        "accept_slow_count": as_cnt,
        "escalate_to_slow_count": esc_cnt,
        "abstain_count": ab_cnt,
        "accepted_coverage": round(cov, 6),
        "all_abstain_failure": (acc_total == 0 and esc_cnt == 0),
        "risk_guarantee_status": (
            "UNDEFINED_NOT_ZERO"
            if (acc_total == 0 and esc_cnt == 0)
            else ("CERTIFIED_CLOPPER_PEARSON_UPPER_BOUND" if cert else "INSUFFICIENT_CALIBRATION_SAMPLE_FOR_RISK_BOUND")
        ),
        "contract_clopper_pearson_upper_risk": round(contract.clopper_pearson_upper_risk, 6),
        "contract_conformal_upper_risk": round(contract.conformal_upper_risk, 6),
        "fast_accept_uncertainty_tau": u_tau,
        "slow_disagreement_abstain_tau": d_tau,
        "cost_units_billed": round(billed_total, 6),
        "always_slow_cost_units": round(always_slow, 6),
        "cost_savings_vs_always_slow_fraction": round(sav_slow, 6),
        "cost_savings_vs_always_both_fraction": round(sav_both, 6),
        "contract_sha256": contract.contract_sha256,
        "claim_authorized": False,
        "scientific_status": "SCIENTIFIC_NO_GO_ABSTAIN",
    }
    if compact_digest:
        res["compact_agent_digest"] = build_compact_agent_digest({**res, "counterfactual_hint": hint})
    if not summary_only:
        res["decisions"] = [
            {"item_id": ids[i], "decision": decisions[i], "selected_value": selected[i]}
            for i in range(n)
        ]
    return res
