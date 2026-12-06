"""Zero-dependency CLI output renderers (`json`, `markdown`, `sarif` v2.1.0) for CI/PR adoption (0225).

Never promotes `claim_authorized` or `SCIENTIFIC_NO_GO_ABSTAIN`.
"""
from __future__ import annotations

import json
from typing import Any, Mapping

SARIF_SCHEMA_URI = "https://json.schemastore.org/sarif-2.1.0.json"
SARIF_VERSION = "2.1.0"


def _extract_findings(subcommand: str, payload: Mapping[str, Any]) -> list[dict[str, str]]:
    findings: list[dict[str, str]] = []
    if subcommand == "audit-neb":
        fa = payload.get("force_convergence_audit") or {}
        if fa.get("perp_only_false_saddle_illusion_detected"):
            findings.append({
                "ruleId": "RHOMBUS-NEB-001",
                "level": "warning",
                "message": (
                    f"Perpendicular-only NEB force illusion or missing Climbing-Image detected "
                    f"(perp_pass={fa.get('perp_force_norm_le_threshold_count')}, raw_pass={fa.get('raw_force_norm_le_threshold_count')}); "
                    "CONVERGED_DFT_NEB_FORWARD_BARRIER disqualified."
                ),
            })
        for ex in payload.get("excluded_pathways") or []:
            findings.append({
                "ruleId": "RHOMBUS-NEB-002",
                "level": "note",
                "message": f"Excluded pathway {ex.get('pathway_key')}: {ex.get('reason')}",
            })
    elif subcommand == "audit-trajectory":
        if payload.get("early_abort_triggered") and isinstance(payload.get("early_abort_event"), Mapping):
            ev = payload["early_abort_event"]
            findings.append({
                "ruleId": "RHOMBUS-TRAJ-001",
                "level": "error",
                "message": f"Trajectory early-aborted at step {ev.get('step_index')}: {ev.get('reason_code')}",
            })
        nc = payload.get("nonconservative_force_audit") or {}
        if nc.get("non_conservative_hallucination_detected"):
            findings.append({
                "ruleId": "RHOMBUS-TRAJ-002",
                "level": "error",
                "message": f"Non-conservative force hallucination detected (max_step_mismatch_eV={nc.get('max_step_work_mismatch_eV')}).",
            })
    elif subcommand in ("cascade-gate", "selective-hop-gate"):
        dec = payload.get("decision") or payload.get("gate_status")
        if dec in ("ABSTAIN", "ABSTAIN_UNCERTIFIED_CONTRACT", "ALL_ABSTAIN_FAILURE", "REQUEST_HIGHER_FIDELITY", "ESCALATE_TO_SLOW"):
            findings.append({
                "ruleId": "RHOMBUS-GATE-001",
                "level": "warning",
                "message": f"Selective gate held or escalated candidate(s): status={dec} reason={payload.get('reason_code') or payload.get('decision_reason_code') or payload.get('risk_guarantee_status')}",
            })
    elif subcommand == "sample-size-plan" and payload.get("release_sample_size_gate") == "HOLD_PUBLIC_RELEASE_INSUFFICIENT_SAMPLE_SIZE":
        findings.append({"ruleId": "RHOMBUS-SAMPLE-001", "level": "warning", "message": f"Public release held: U_CP={payload.get('observed_clopper_pearson_upper_risk')} > alpha={payload.get('target_risk_alpha')} (accepted_deficit={payload.get('accepted_sample_deficit')}, group_deficit={payload.get('disjoint_group_deficit')})."})
    elif subcommand == "reproduce-paper":
        findings.append({"ruleId": "RHOMBUS-REPRO-001", "level": "note", "message": f"Verified {payload.get('receipts_verified_count', 0)} canonical receipts and reproduced Tables 1-5 (claim_authorized=False)."})
    if not findings:
        findings.append({
            "ruleId": "RHOMBUS-INFO-000",
            "level": "note",
            "message": f"Rhombus {subcommand} completed (claim_authorized={payload.get('claim_authorized', False)}).",
        })
    return findings


def render_markdown_report(subcommand: str, payload: Mapping[str, Any], *, cli_version: str = "0.2.0") -> str:
    lines = [
        f"## Rhombus `{subcommand}` Report (`v{cli_version}`)",
        "",
        "| Key | Value |",
        "|:---|:---|",
    ]
    skip = {"rows", "decisions", "segments", "excluded_pathways", "pareto_grid", "winding_witness_bounds"}
    for k in sorted(payload.keys()):
        if k in skip:
            continue
        v = payload[k]
        val_str = json.dumps(v, ensure_ascii=True, sort_keys=True) if isinstance(v, (dict, list)) else str(v)
        if len(val_str) > 120:
            val_str = val_str[:117] + "..."
        lines.append(f"| `{k}` | `{val_str}` |")
    findings = _extract_findings(subcommand, payload)
    lines.extend(["", "### Findings & Epistemic Guardrails", ""])
    for f in findings[:20]:
        lines.append(f"- **[{f['level'].upper()}] `{f['ruleId']}`**: {f['message']}")
    lines.append("")
    lines.append("> *Epistemic Notice:* Operational execution never authorizes a scientific PASS (`claim_authorized = False`).")
    return "\n".join(lines) + "\n"


def render_sarif_report(subcommand: str, payload: Mapping[str, Any], *, target_uri: str = "rhombus-input.json", cli_version: str = "0.2.0") -> dict[str, Any]:
    findings = _extract_findings(subcommand, payload)
    rules_seen: dict[str, dict[str, Any]] = {}
    results: list[dict[str, Any]] = []
    for f in findings:
        rid = f["ruleId"]
        if rid not in rules_seen:
            rules_seen[rid] = {"id": rid, "shortDescription": {"text": f"Rhombus {subcommand} check ({rid})"}}
        results.append({
            "ruleId": rid,
            "level": f["level"],
            "message": {"text": f["message"]},
            "locations": [{"physicalLocation": {"artifactLocation": {"uri": target_uri}}}],
            "properties": {"claim_authorized": False},
        })
    return {
        "$schema": SARIF_SCHEMA_URI,
        "version": SARIF_VERSION,
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "Rhombus",
                        "version": cli_version,
                        "informationUri": "https://github.com/wt2018mask/Rhombus",
                        "rules": list(rules_seen.values()),
                    }
                },
                "results": results,
            }
        ],
    }


def format_cli_payload(payload: Mapping[str, Any], *, fmt: str, subcommand: str, target_uri: str = "rhombus-input.json", cli_version: str = "0.2.0") -> str:
    if fmt == "json":
        return json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n"
    if fmt == "markdown":
        return render_markdown_report(subcommand, payload, cli_version=cli_version)
    if fmt == "sarif":
        sarif_doc = render_sarif_report(subcommand, payload, target_uri=target_uri, cli_version=cli_version)
        return json.dumps(sarif_doc, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n"
    raise ValueError(f"UNSUPPORTED_OUTPUT_FORMAT:{fmt}")
