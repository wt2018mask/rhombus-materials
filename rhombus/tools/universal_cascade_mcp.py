"""Opt-in read-only batch universal FinOps cascade MCP tool (0222).

Preserves the exact 6 default MCP tools when unbound; exposes
`evaluate_universal_cascade_gate` ONLY when host-bound to a SHA-256 verified
`FrozenCascadeContract` JSON. Pure stdlib compatible (`numpy` optional).
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping

from rhombus.validation.universal_cascade import (
    load_frozen_cascade_contract,
    decide_universal_cascade_batch,
)

UNIVERSAL_CASCADE_TOOL_NAME = "evaluate_universal_cascade_gate"
MAX_MCP_BATCH_CANDIDATES = 256

_UNIVERSAL_CASCADE_TOOL_SPEC: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": UNIVERSAL_CASCADE_TOOL_NAME,
        "description": (
            "Evaluate 1..256 domain-general Stage-1/Stage-2 candidates under a "
            "host-pinned finite-sample Clopper-Pearson calibrated cascade contract, "
            "emitting ACCEPT_FAST, ESCALATE_TO_SLOW, ACCEPT_SLOW, or ABSTAIN plus "
            "a <120-token compact_agent_digest. Never executes compute or authorizes PASS."
        ),
        "parameters": {
            "type": "object",
            "additionalProperties": False,
            "required": ["candidates"],
            "properties": {
                "candidates": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": MAX_MCP_BATCH_CANDIDATES,
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["item_id", "fast_score", "fast_uncertainty"],
                        "properties": {
                            "item_id": {"type": "string", "minLength": 1, "maxLength": 128},
                            "fast_score": {"type": "number"},
                            "fast_uncertainty": {"type": "number", "minimum": 0.0},
                            "fast_valid": {"type": "boolean", "default": True},
                            "slow_score": {"type": ["number", "null"]},
                            "slow_valid": {"type": "boolean", "default": True},
                        },
                    },
                },
                "summary_only": {"type": "boolean", "default": False},
            },
        },
    },
}


def list_universal_cascade_tool_specs() -> list[dict[str, Any]]:
    return [deepcopy(_UNIVERSAL_CASCADE_TOOL_SPEC)]


class ReadOnlyUniversalCascadeTools:
    """Host-bound read-only batch cascade router for AI agents over MCP."""

    def __init__(self, *, contract_path: Path) -> None:
        self._contract = load_frozen_cascade_contract(Path(contract_path))

    def call_tool(self, name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
        if name != UNIVERSAL_CASCADE_TOOL_NAME:
            raise ValueError(f"Unsupported universal cascade tool: {name}")
        if not isinstance(arguments, Mapping) or set(arguments) - {"candidates", "summary_only"}:
            raise ValueError("Exact universal cascade tool fields required")
        cands = arguments.get("candidates")
        if not isinstance(cands, list) or not 1 <= len(cands) <= MAX_MCP_BATCH_CANDIDATES:
            raise ValueError("candidates must be a non-empty list up to 256 items")
        sum_only = arguments.get("summary_only", False)
        if type(sum_only) is not bool:
            raise ValueError("summary_only must be boolean")
        allowed_item_keys = {"item_id", "fast_score", "fast_uncertainty", "fast_valid", "slow_score", "slow_valid"}
        for item in cands:
            if not isinstance(item, Mapping) or set(item) - allowed_item_keys:
                raise ValueError("Unexpected candidate item field")
        out = decide_universal_cascade_batch(
            self._contract,
            cands,
            summary_only=sum_only,
            compact_digest=True,
        )
        out["operational_status"] = "SUCCEEDED"
        out["scientific_verdict"] = "INDETERMINATE"
        return out
