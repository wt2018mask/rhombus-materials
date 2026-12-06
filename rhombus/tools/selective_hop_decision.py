"""Gate 3 restricted, provenance- and applicability-gated selective hop decision tool (0213).

Activated ONLY when bound to host-verified `0210` Gate 0 contract and `0212`
one-shot `HELDOUT_EVAL` Gate 2 evaluation receipt (`vs_MACE_MP_0_SMALL ==
DEMONSTRATED`).

Never runs models, never reads file paths from tool arguments, never conflates
`DIRECTIONAL_DISCRETE_BARRIER` with `CONVERGED_DFT_NEB_FORWARD_BARRIER` or
`IONIC_CONDUCTIVITY`, and NEVER promotes `scientific_verdict` to `PASS` or
authorizes material qualification (`claim_authorized = False`).
"""
from __future__ import annotations

from copy import deepcopy
import math
from pathlib import Path
from typing import Any, Mapping

from rhombus.benchmark.fp_deerr_cohort_audit import (
    COLLAPSED_DISP_FLOOR_A,
    SECONDARY_DISP_CEIL_A,
)
from rhombus.benchmark.fp_deerr_preregistration import (
    FORBIDDEN_LABEL_KEYS,
    PRIMARY_DEFINITION,
    PRIMARY_OBSERVABLE,
    _assert_no_forbidden_keys,
    read_regular_bytes_bounded,
)
from rhombus.benchmark.tier_a_preregistration import digest, parse_json

TOOL_NAME = "evaluate_selective_hop_decision"

_SELECTIVE_HOP_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Evaluate a pre-computed single-hop barrier pair (MACE-MP-0 small & "
            "MACE-MPA-0 medium) under the frozen 0210/0212 Rhombus selective "
            "decision gate, emitting ACCEPT, ABSTAIN, or REQUEST_HIGHER_FIDELITY "
            "with explicit uncertainty, applicability, and non-qualification codes. "
            "Do NOT use for saddle-certified CI-NEB, 3D percolation, or conductivity."
        ),
        "parameters": {
            "type": "object",
            "additionalProperties": False,
            "required": [
                "candidate_id",
                "observable_id",
                "mobile_species",
                "orientation_resolved",
                "endpoint_displacement_angstrom",
                "secondary_atom_displacement_angstrom",
                "mace_small_directional_barrier_eV",
                "mace_medium_directional_barrier_eV",
            ],
            "properties": {
                "candidate_id": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 256,
                    "description": "Candidate or pathway identifier",
                },
                "observable_id": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 128,
                    "description": "Must be DIRECTIONAL_DISCRETE_BARRIER to match Gate 0/2 scope",
                },
                "mobile_species": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 8,
                    "description": "Migrating ion symbol (qualified scope: Li only)",
                },
                "orientation_resolved": {
                    "type": "boolean",
                    "description": "Whether endpoint atom correspondence is direct/resolved",
                },
                "endpoint_displacement_angstrom": {
                    "type": "number",
                    "minimum": 0.0,
                    "maximum": 50.0,
                    "description": "Primary migrating-ion MIC displacement between endpoints in Angstrom",
                },
                "secondary_atom_displacement_angstrom": {
                    "type": "number",
                    "minimum": 0.0,
                    "maximum": 50.0,
                    "description": "Second-largest atomic MIC displacement in Angstrom",
                },
                "mace_small_directional_barrier_eV": {
                    "type": "number",
                    "minimum": -5.0,
                    "maximum": 50.0,
                    "description": "MACE-MP-0 small max(E_images)-E_initial in eV",
                },
                "mace_medium_directional_barrier_eV": {
                    "type": "number",
                    "minimum": -5.0,
                    "maximum": 50.0,
                    "description": "MACE-MPA-0 medium max(E_images)-E_initial in eV",
                },
                "g0g1_segment_qualification": {
                    "type": "string",
                    "enum": ["NOT_RUN", "CERTIFIED_ANALYTIC_SUBDOMAIN", "DIAGNOSTIC", "ABSTAIN"],
                    "default": "NOT_RUN",
                    "description": "Optional G0-G1 fixed-potential segment diagnostic status",
                },
            },
        },
    },
}


def list_selective_hop_tool_specs() -> list[dict[str, Any]]:
    return [deepcopy(_SELECTIVE_HOP_SCHEMA)]


class ReadOnlySelectiveHopDecisionTools:
    """Host-bound Gate 3 selective decision gate verified against 0210 & 0212 receipts."""

    def __init__(self, *, gate0_contract_path: Path, gate2_evaluation_path: Path) -> None:
        raw_g0 = read_regular_bytes_bounded(Path(gate0_contract_path), max_bytes=256 * 1024)
        raw_g2 = read_regular_bytes_bounded(Path(gate2_evaluation_path), max_bytes=512 * 1024)
        g0 = parse_json(raw_g0)
        g2 = parse_json(raw_g2)
        _assert_no_forbidden_keys(g0, forbidden=FORBIDDEN_LABEL_KEYS)
        _assert_no_forbidden_keys(g2, forbidden=FORBIDDEN_LABEL_KEYS)

        g0_body = {k: v for k, v in g0.items() if k != "contract_canonical_sha256"}
        if g0.get("contract_canonical_sha256") != digest(g0_body):
            raise ValueError("GATE0_CONTRACT_HASH_MISMATCH")
        g2_body = {k: v for k, v in g2.items() if k != "evaluation_canonical_sha256"}
        if g2.get("evaluation_canonical_sha256") != digest(g2_body):
            raise ValueError("GATE2_EVALUATION_HASH_MISMATCH")
        if g2.get("gate0_contract_sha256") != g0["contract_canonical_sha256"]:
            raise ValueError("GATE2_NOT_BOUND_TO_GATE0_CONTRACT")

        verdict = g2.get("gate2_verdict") or {}
        if (
            verdict.get("gate2_solo_public_benchmark_outcome")
            != "DEMONSTRATED_ON_RETROSPECTIVE_SOLO_BENCHMARK"
            or verdict.get("selective_meets_preregistered_risk_and_coverage_on_heldout") is not True
            or verdict.get("paired_advantage_vs_at_least_one_mace_baseline") is not True
        ):
            raise ValueError("GATE3_TOOL_REQUIRES_DEMONSTRATED_GATE2_EVIDENCE")

        pol = g2["frozen_calibration_policy"]
        self._gate0_sha256: str = g0["contract_canonical_sha256"]
        self._gate2_sha256: str = g2["evaluation_canonical_sha256"]
        self._tau_eV: float = float(pol["tau_cross_mace_disagreement_eV"])
        self._escalate_concerted: bool = bool(pol["escalate_concerted_hops"])
        self._primary_predictor: str = str(pol["primary_predictor"])
        self._vs_small_outcome: str = str(
            g2["heldout_paired_comparisons"]["vs_MACE_MP_0_SMALL"]["utility_outcome"]
        )
        self._vs_medium_outcome: str = str(
            g2["heldout_paired_comparisons"]["vs_MACE_MPA_0_MEDIUM"]["utility_outcome"]
        )
        self._heldout_cov: float = float(
            g2["heldout_eval_one_shot_summaries"][pol["policy_id"]]["coverage"]
        )
        self._heldout_risk: float = float(
            g2["heldout_eval_one_shot_summaries"][pol["policy_id"]]["false_accept_risk"]
        )

    def call_tool(self, name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
        if name != TOOL_NAME:
            raise ValueError(f"Unsupported selective hop tool: {name}")
        if type(arguments) is not dict:
            raise ValueError("Arguments must be a JSON object")

        allowed_keys = set(_SELECTIVE_HOP_SCHEMA["function"]["parameters"]["properties"])
        req_keys = set(_SELECTIVE_HOP_SCHEMA["function"]["parameters"]["required"])
        if not req_keys.issubset(arguments.keys()) or set(arguments.keys()) - allowed_keys:
            raise ValueError("Exact selective hop tool fields required")

        cid = arguments["candidate_id"]
        obs = arguments["observable_id"]
        species = arguments["mobile_species"]
        orient_ok = arguments["orientation_resolved"]
        if (
            type(cid) is not str
            or not cid.strip()
            or len(cid) > 256
            or type(obs) is not str
            or not obs.strip()
            or type(species) is not str
            or not species.strip()
            or type(orient_ok) is not bool
        ):
            raise ValueError("Invalid string or boolean argument")

        nums: dict[str, float] = {}
        for k in (
            "endpoint_displacement_angstrom",
            "secondary_atom_displacement_angstrom",
            "mace_small_directional_barrier_eV",
            "mace_medium_directional_barrier_eV",
        ):
            v = arguments[k]
            if type(v) not in (int, float) or isinstance(v, bool) or not math.isfinite(v):
                raise ValueError(f"Non-finite or non-numeric argument: {k}")
            nums[k] = float(v)
        if nums["endpoint_displacement_angstrom"] < 0.0 or nums["secondary_atom_displacement_angstrom"] < 0.0:
            raise ValueError("Displacements must be non-negative")

        g0g1_qual = arguments.get("g0g1_segment_qualification", "NOT_RUN")
        if g0g1_qual not in ("NOT_RUN", "CERTIFIED_ANALYTIC_SUBDOMAIN", "DIAGNOSTIC", "ABSTAIN"):
            raise ValueError("Invalid g0g1_segment_qualification")

        base_limitations = [
            "SOLO_RETROSPECTIVE_PUBLIC_BENCHMARK_NOT_PHYSICAL_QUALIFICATION",
            "REGULAR_NEB_7_IMAGE_DIRECTIONAL_PROXY_NOT_CLIMBING_IMAGE_SADDLE",
            f"GATE2_VS_MACE_MP_0_SMALL:{self._vs_small_outcome}",
            f"GATE2_VS_MACE_MPA_0_MEDIUM:{self._vs_medium_outcome}",
            "MPTRJ_SALEX_HOST_TRAINING_OVERLAP_UNKNOWN",
            "MACE_RELEASE_CHECKPOINTS_UNSIGNED_BY_UPSTREAM_PUBLISHER",
            "G0G1_SEGMENT_BOUND_DOES_NOT_QUALIFY_HAMILTONIAN_PHYSICS",
        ]

        disagreement_eV = abs(
            nums["mace_medium_directional_barrier_eV"] - nums["mace_small_directional_barrier_eV"]
        )
        is_concerted = nums["secondary_atom_displacement_angstrom"] >= SECONDARY_DISP_CEIL_A
        if is_concerted:
            base_limitations.append("SECONDARY_ATOM_DISPLACEMENT_CONCERTED_OR_HOST_REARRANGED")

        # 1. Strict observable non-conflation gate
        if obs != PRIMARY_OBSERVABLE:
            return self._response(
                candidate_id=cid,
                decision="ABSTAIN",
                reason_code="OBSERVABLE_CONFLATION_OR_UNSUPPORTED_OBSERVABLE",
                domain_status="UNQUALIFIED",
                scientific_verdict="NOT_APPLICABLE",
                selected_barrier_eV=None,
                disagreement_eV=disagreement_eV,
                g0g1_qualification=g0g1_qual,
                limitations=base_limitations,
            )

        # 2. Mobile species applicability gate (Li only; Na/others excluded as in 0207)
        if species != "Li":
            return self._response(
                candidate_id=cid,
                decision="ABSTAIN",
                reason_code="UNQUALIFIED_MOBILE_SPECIES_LI_ONLY",
                domain_status="FAR_OOD",
                scientific_verdict="NOT_APPLICABLE",
                selected_barrier_eV=None,
                disagreement_eV=disagreement_eV,
                g0g1_qualification=g0g1_qual,
                limitations=base_limitations,
            )

        # 3. Geometry & orientation validity gates (mirrors 0207 exclusions 19991|1, 247216|199, 32326|103)
        if not orient_ok:
            return self._response(
                candidate_id=cid,
                decision="ABSTAIN",
                reason_code="ENDPOINT_ORIENTATION_UNRESOLVED",
                domain_status="UNQUALIFIED",
                scientific_verdict="INDETERMINATE",
                selected_barrier_eV=None,
                disagreement_eV=disagreement_eV,
                g0g1_qualification=g0g1_qual,
                limitations=base_limitations,
            )
        if nums["endpoint_displacement_angstrom"] < COLLAPSED_DISP_FLOOR_A:
            return self._response(
                candidate_id=cid,
                decision="ABSTAIN",
                reason_code="COLLAPSED_ENDPOINTS_BELOW_0P50_ANGSTROM",
                domain_status="UNQUALIFIED",
                scientific_verdict="INDETERMINATE",
                selected_barrier_eV=None,
                disagreement_eV=disagreement_eV,
                g0g1_qualification=g0g1_qual,
                limitations=base_limitations,
            )

        # 4. Frozen 0212 calibration rule evaluation
        pred_val = (
            nums["mace_medium_directional_barrier_eV"]
            if self._primary_predictor == "MEDIUM"
            else 0.5 * (nums["mace_small_directional_barrier_eV"] + nums["mace_medium_directional_barrier_eV"])
        )
        if (self._escalate_concerted and is_concerted) or disagreement_eV > self._tau_eV:
            return self._response(
                candidate_id=cid,
                decision="REQUEST_HIGHER_FIDELITY",
                reason_code="CROSS_MODEL_DISAGREEMENT_EXCEEDS_FROZEN_TAU_EV",
                domain_status="NEAR_OOD",
                scientific_verdict="INDETERMINATE",
                selected_barrier_eV=None,
                disagreement_eV=disagreement_eV,
                g0g1_qualification=g0g1_qual,
                limitations=base_limitations,
            )

        return self._response(
            candidate_id=cid,
            decision="ACCEPT",
            reason_code="WITHIN_FROZEN_GATE2_CROSS_MACE_DISAGREEMENT_THRESHOLD",
            domain_status="NEAR_OOD" if is_concerted else "UNQUALIFIED",
            scientific_verdict="INDETERMINATE",
            selected_barrier_eV=round(pred_val, 6),
            disagreement_eV=disagreement_eV,
            g0g1_qualification=g0g1_qual,
            limitations=base_limitations,
        )

    def _response(
        self,
        *,
        candidate_id: str,
        decision: str,
        reason_code: str,
        domain_status: str,
        scientific_verdict: str,
        selected_barrier_eV: float | None,
        disagreement_eV: float,
        g0g1_qualification: str,
        limitations: list[str],
    ) -> dict[str, Any]:
        return {
            "candidate_id": candidate_id,
            "capability": TOOL_NAME,
            "observable_id": PRIMARY_OBSERVABLE,
            "observable_definition": PRIMARY_DEFINITION,
            "unit": "eV",
            "operational_status": "SUCCEEDED",
            "scientific_verdict": scientific_verdict,
            "claim_authorized": False,
            "production_authorized": False,
            "decision": decision,
            "decision_reason_code": reason_code,
            "selected_directional_discrete_barrier_eV": selected_barrier_eV,
            "applicability": {
                "domain_id": "SOLID_STATE_LITHIUM_IONIC_CONDUCTORS",
                "domain_status": domain_status,
                "g0g1_segment_qualification": g0g1_qualification,
                "hamiltonian_physics_qualified": False,
            },
            "uncertainty": {
                "cross_mace_abs_disagreement_eV": round(disagreement_eV, 6),
                "frozen_disagreement_threshold_eV": self._tau_eV,
                "heldout_empirical_coverage": round(self._heldout_cov, 4),
                "heldout_empirical_false_accept_risk": round(self._heldout_risk, 4),
            },
            "limitations": limitations,
            "evidence_ids": [
                f"gate0_contract:sha256:{self._gate0_sha256}",
                f"gate2_heldout_eval:sha256:{self._gate2_sha256}",
            ],
        }
