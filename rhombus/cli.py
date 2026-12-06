"""Canonical Rhombus 2.0 command-line interface (`rhombus`).

Subcommands import heavy atomistic dependencies (`pymatgen`, `scipy`) lazily so
lightweight invocations (`--version`, `--help`, `roadmap-status`, `cascade-profile`)
execute without cold-start import overhead.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import stat
import sys
from typing import Sequence

CLI_VERSION = "1.0.1"
MAX_INPUT_FILE_BYTES = 32 * 1024 * 1024


def read_regular_bytes_bounded(path: Path, *, max_bytes: int) -> bytes:
    p = Path(path)
    tags = (getattr(stat, "IO_REPARSE_TAG_SYMLINK", 0xA000000C), getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", 0xA0000003))
    if p.is_symlink() or (p.parent != p and p.parent.is_symlink()): raise ValueError("SYMLINK_PATH_FORBIDDEN")
    s0 = os.stat(p, follow_symlinks=False)
    if stat.S_ISLNK(s0.st_mode) or getattr(s0, "st_reparse_tag", 0) in tags: raise ValueError("SYMLINK_PATH_FORBIDDEN")
    if not stat.S_ISREG(s0.st_mode): raise ValueError("REGULAR_FILE_REQUIRED")
    if s0.st_size <= 0 or s0.st_size > max_bytes: raise ValueError("FILE_SIZE_OUT_OF_BOUNDS")
    fd = os.open(p, os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0))
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or (s0.st_ino and st.st_ino and s0.st_ino != st.st_ino) or (s0.st_dev and st.st_dev and s0.st_dev != st.st_dev):
            raise ValueError("REGULAR_FILE_REQUIRED")
        if st.st_size <= 0 or st.st_size > max_bytes: raise ValueError("FILE_SIZE_OUT_OF_BOUNDS")
        chunks: list[bytes] = []; total = 0
        while chunk := os.read(fd, min(65536, max_bytes - total + 1)):
            total += len(chunk)
            if total > max_bytes: raise ValueError("FILE_SIZE_EXCEEDS_MAX_BYTES_DURING_READ")
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)



def _parse_strict_json_any(raw: bytes, *, max_bytes: int) -> object:
    if len(raw) > max_bytes: raise ValueError("JSON_INPUT_EXCEEDS_MAX_BYTES")
    def _no_dup(pairs):
        obj = {}
        for k, v in pairs:
            if k in obj: raise ValueError(f"DUPLICATE_JSON_KEY:{k}")
            obj[k] = v
        return obj
    def _no_nonfinite(tok: str): raise ValueError(f"NONFINITE_JSON_CONSTANT:{tok}")
    try: parsed = json.loads(raw.decode("utf-8"), object_pairs_hook=_no_dup, parse_constant=_no_nonfinite)
    except RecursionError as exc: raise ValueError("JSON_NESTING_DEPTH_EXCEEDED") from exc
    stk = [(parsed, 0)]
    while stk:
        cur, d = stk.pop()
        if isinstance(cur, dict):
            if d + 1 > 64: raise ValueError("JSON_NESTING_DEPTH_EXCEEDED")
            stk.extend((v, d + 1) for v in cur.values() if isinstance(v, (dict, list)))
        elif isinstance(cur, list):
            if d + 1 > 64: raise ValueError("JSON_NESTING_DEPTH_EXCEEDED")
            stk.extend((v, d + 1) for v in cur if isinstance(v, (dict, list)))
    return parsed



def _parse_strict_json_bytes(raw: bytes, *, max_bytes: int) -> dict:
    parsed = _parse_strict_json_any(raw, max_bytes=max_bytes)
    if not isinstance(parsed, dict):
        raise ValueError("JSON_OBJECT_ROOT_REQUIRED")
    return parsed


def _write_json_output(payload: dict, output_path: Path | None, *, fmt: str = "json", subcommand: str = "rhombus") -> None:
    if fmt == "json":
        rendered = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n"
    else:
        from rhombus.reporting import format_cli_payload
        rendered = format_cli_payload(payload, fmt=fmt, subcommand=subcommand, cli_version=CLI_VERSION)
    if output_path is None:
        sys.stdout.write(rendered)
        return
    out = Path(output_path)
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Refusing to overwrite existing output path: {out}")
    if not out.parent.is_dir():
        raise FileNotFoundError(f"Output parent directory does not exist: {out.parent}")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(out, flags, 0o644)
    with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(rendered)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rhombus",
        description="Rhombus: fail-closed atomistic dataset forensics, leak-free splitting, segment bounds, and MCP control plane.",
    )
    parser.add_argument("--version", action="version", version=f"rhombus {CLI_VERSION}")
    parser.add_argument("--format", choices=("json", "markdown", "sarif"), default="json", help="Output format (json, markdown, or SARIF 2.1.0).")
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_road = sub.add_parser("roadmap-status", help="Print the verified productization & scientific status summary JSON.")
    for _sp in (): pass
    p_road.add_argument("--repo-root", type=Path, default=Path("."))

    p_aud = sub.add_parser("audit-neb", help="Run zero-label NEB pathway forensics on a .json or .json.gz dataset.")
    p_aud.add_argument("input_path", type=Path)
    p_aud.add_argument("--carrier", type=str, default=None)
    p_aud.add_argument("--force-threshold", type=float, default=0.055)
    p_aud.add_argument("--collapsed-floor", type=float, default=0.50)
    p_aud.add_argument("--secondary-ceil", type=float, default=0.80)
    p_aud.add_argument("--summary-only", action="store_true")
    p_aud.add_argument("--output", type=Path, default=None)

    p_spl = sub.add_parser("split-structures", help="Partition crystal records into leak-free CALIBRATION_DEV and HELDOUT_EVAL splits.")
    p_spl.add_argument("input_json", type=Path)
    p_spl.add_argument("--calibration-fraction", type=float, default=0.50)
    p_spl.add_argument("--output", type=Path, default=None)

    p_seg = sub.add_parser("segment-bound", help="Certify fixed pairwise-cutoff 1D segment maximum bracket or reproduce diagonal counterexample.")
    seg_grp = p_seg.add_mutually_exclusive_group(required=True)
    seg_grp.add_argument("--counterexample", action="store_true")
    seg_grp.add_argument("--input-json", type=Path)
    seg_grp.add_argument("--polyline-json", type=Path)
    p_seg.add_argument("--tolerance-ev", type=float, default=1e-4)
    p_seg.add_argument("--cutoff-angstrom", type=float, default=8.0)
    p_seg.add_argument("--output", type=Path, default=None)

    p_gate = sub.add_parser("selective-hop-gate", help="Evaluate a candidate under the frozen 0210/0212 Rhombus selective decision gate.")
    p_gate.add_argument("--gate0-contract", required=True, type=Path)
    p_gate.add_argument("--gate2-evaluation", required=True, type=Path)
    p_gate.add_argument("--candidate-json", required=True, type=Path)
    p_gate.add_argument("--output", type=Path, default=None)

    p_cas = sub.add_parser("cascade-profile", help="Sweep two-stage fast-to-slow cascade budgets and compute CPU savings Pareto curve.")
    p_cas.add_argument("input_json", type=Path, help="JSON file with {'rows': [...]} or list of two-stage row dicts")
    p_cas.add_argument("--disagreement-tau", type=float, default=0.073215)
    p_cas.add_argument("--severe-delta", type=float, default=0.15)
    p_cas.add_argument("--output", type=Path, default=None)

    p_cg = sub.add_parser("cascade-gate", help="Evaluate single or batch items under a frozen 0222 universal cascade contract.")
    p_cg.add_argument("--contract", required=True, type=Path)
    p_cg.add_argument("--input", required=True, type=Path)
    p_cg.add_argument("--summary-only", action="store_true")
    p_cg.add_argument("--compact-digest", action="store_true")
    p_cg.add_argument("--output", type=Path, default=None)

    p_trj = sub.add_parser("audit-trajectory", help="Audit an optimization trajectory JSON for early-abort triggers & non-conservative force hallucinations.")
    p_trj.add_argument("input_json", type=Path)
    p_trj.add_argument("--output", type=Path, default=None)

    p_ovl = sub.add_parser("audit-overlap-v2", help="Run memory-bounded v2 composition-bucket overlap audit (rejects v1 site-count SQLite).")
    p_ovl.add_argument("--targets", required=True, type=Path)
    p_ovl.add_argument("--source-jsonl", required=True, type=Path)
    p_ovl.add_argument("--output", type=Path, default=None)

    p_vasp = sub.add_parser("qualify-vasp-neb", help="Bidirectionally qualify raw VASP INCAR + image OUTCARs for LCLIMB=.TRUE. CI-NEB admissibility.")
    p_vasp.add_argument("bundle_json", type=Path)
    p_vasp.add_argument("--force-threshold", type=float, default=0.05)
    p_vasp.add_argument("--output", type=Path, default=None)

    p_ssp = sub.add_parser("sample-size-plan", help="Compute exact Clopper-Pearson & cluster sample-size plans or audit release readiness.")
    p_ssp.add_argument("--alpha", type=float, default=0.10)
    p_ssp.add_argument("--delta", type=float, default=0.05)
    p_ssp.add_argument("--coverage", type=float, default=0.80)
    p_ssp.add_argument("--rho-icc", type=float, default=0.25)
    p_ssp.add_argument("--audit-0212", type=Path, default=None)
    p_ssp.add_argument("--audit-0228", type=Path, default=None)
    p_ssp.add_argument("--output", type=Path, default=None)

    p_rep = sub.add_parser("reproduce-paper", help="Verify 0207-0228 receipt SHA-256s and reproduce paper Tables 1-5.")
    p_rep.add_argument("--repo-root", type=Path, default=Path("."))
    p_rep.add_argument("--skip-g0g1-live", action="store_true")
    p_rep.add_argument("--output", type=Path, default=None)

    p_mcp = sub.add_parser("mcp-serve", help="Start local read-only Rhombus stdio MCP v2 server.")
    p_mcp.add_argument("mcp_args", nargs=argparse.REMAINDER)

    for _name, _sp in sub.choices.items():
        if _name != "mcp-serve":
            _sp.add_argument("--format", dest="sub_format", choices=("json", "markdown", "sarif"), default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        if args.subcommand == "roadmap-status":
            repo_root = Path(args.repo_root)
            contract_path = repo_root / "data" / "development" / "0215-productization-roadmap-v1.json"
            current_path = repo_root / "data" / "development" / "CURRENT.json"
            payload: dict = {"cli_version": CLI_VERSION}
            if contract_path.exists() or contract_path.is_symlink():
                raw = read_regular_bytes_bounded(contract_path, max_bytes=256 * 1024)
                payload["roadmap_contract"] = _parse_strict_json_bytes(raw, max_bytes=256 * 1024)
            else:
                payload["roadmap_contract"] = None
            if current_path.exists() or current_path.is_symlink():
                cur = _parse_strict_json_bytes(read_regular_bytes_bounded(current_path, max_bytes=64 * 1024), max_bytes=64 * 1024)
                codes = cur.get("state_codes") if isinstance(cur.get("state_codes"), list) else []
                payload["continuity_current"] = {
                    "checkpoint_index": cur.get("checkpoint_index"),
                    "recorded_date": cur.get("recorded_date"),
                    "mode": cur.get("mode"),
                    "integration": cur.get("integration"),
                    "frontier": cur.get("frontier"),
                    "state_codes": codes,
                    "milestone_effective_status": {
                        "STEP_1_GENERAL_VALIDATION_SDK_AND_CANONICAL_CLI": "IMPLEMENTED_IN_0215",
                        "STEP_2_TWO_STAGE_COMPUTE_SAVING_CASCADE_ROUTER_DIAGNOSTIC": "IMPLEMENTED_IN_0216" if "TWO_STAGE_CASCADE_ROUTER_0216" in codes else "PLANNED",
                        "STEP_3_ADOPTION_READY_DOCS_AND_DROP_IN_CI_MCP_TEMPLATES": "IMPLEMENTED_IN_0217" if "ADOPTION_QUICKSTART_AND_TEMPLATES_0217" in codes else "PLANNED",
                    },
                }
            _write_json_output(payload, None, fmt=(args.sub_format or args.format), subcommand=args.subcommand)
            return 0


        if args.subcommand == "audit-neb":
            from rhombus.validation.pathway_forensics import audit_neb_pathway_file_zero_label

            report = audit_neb_pathway_file_zero_label(
                args.input_path,
                target_mobile_species=args.carrier,
                force_threshold_eV_per_A=args.force_threshold,
                collapsed_disp_floor_A=args.collapsed_floor,
                secondary_disp_ceil_A=args.secondary_ceil,
            )
            if args.summary_only:
                report = {k: v for k, v in report.items() if k != "rows"}
            _write_json_output(report, args.output, fmt=(args.sub_format or args.format), subcommand=args.subcommand)
            return 0

        if args.subcommand == "split-structures":
            from rhombus.validation.pathway_forensics import split_structures_leak_free

            raw = read_regular_bytes_bounded(args.input_json, max_bytes=MAX_INPUT_FILE_BYTES)
            parsed = _parse_strict_json_any(raw, max_bytes=MAX_INPUT_FILE_BYTES)
            records = parsed["records"] if isinstance(parsed, dict) and "records" in parsed else parsed
            split_doc = split_structures_leak_free(records, calibration_fraction=args.calibration_fraction)
            _write_json_output(split_doc, args.output, fmt=(args.sub_format or args.format), subcommand=args.subcommand)
            return 0

        if args.subcommand == "segment-bound":
            from rhombus.transport.certified_segment_bound import (
                bound_fixed_potential_segment_maximum,
                bound_piecewise_linear_path_maximum,
                reproduce_diagonal_edge_counterexample,
            )

            if args.counterexample:
                res = reproduce_diagonal_edge_counterexample()
            elif args.polyline_json is not None:
                from pymatgen.core import Structure
                from rhombus.transport.bvse_parameters import build_site_evaluator
                raw = read_regular_bytes_bounded(args.polyline_json, max_bytes=4 * 1024 * 1024)
                spec = _parse_strict_json_bytes(raw, max_bytes=4 * 1024 * 1024)
                st = Structure.from_dict(spec["structure"])
                ev = build_site_evaluator(st, periodic_cutoff_A=float(args.cutoff_angstrom))
                res = bound_piecewise_linear_path_maximum(spec["vertices_cartesian_A"], ev, tolerance_eV=float(args.tolerance_ev))
            else:
                from pymatgen.core import Structure
                from rhombus.transport.bvse_parameters import build_site_evaluator

                raw = read_regular_bytes_bounded(args.input_json, max_bytes=4 * 1024 * 1024)
                spec = _parse_strict_json_bytes(raw, max_bytes=4 * 1024 * 1024)
                st = Structure.from_dict(spec["structure"])
                ev = build_site_evaluator(st, periodic_cutoff_A=float(args.cutoff_angstrom))
                res = bound_fixed_potential_segment_maximum(
                    spec["start_cartesian_A"], spec["end_cartesian_A"], ev, tolerance_eV=float(args.tolerance_ev)
                )
            _write_json_output(res, args.output, fmt=(args.sub_format or args.format), subcommand=args.subcommand)
            return 0

        if args.subcommand == "selective-hop-gate":
            from rhombus.tools.selective_hop_decision import (
                TOOL_NAME as SELECTIVE_HOP_TOOL,
                ReadOnlySelectiveHopDecisionTools,
            )

            gate = ReadOnlySelectiveHopDecisionTools(
                gate0_contract_path=args.gate0_contract,
                gate2_evaluation_path=args.gate2_evaluation,
            )
            raw = read_regular_bytes_bounded(args.candidate_json, max_bytes=128 * 1024)
            cand = _parse_strict_json_bytes(raw, max_bytes=128 * 1024)
            res = gate.call_tool(SELECTIVE_HOP_TOOL, cand)
            _write_json_output(res, args.output, fmt=(args.sub_format or args.format), subcommand=args.subcommand)
            return 0

        if args.subcommand == "cascade-profile":
            from rhombus.validation.cascade_router import profile_cascade_pareto_grid

            raw = read_regular_bytes_bounded(args.input_json, max_bytes=MAX_INPUT_FILE_BYTES)
            parsed = _parse_strict_json_any(raw, max_bytes=MAX_INPUT_FILE_BYTES)
            rows = parsed["rows"] if isinstance(parsed, dict) and "rows" in parsed else parsed
            prof = profile_cascade_pareto_grid(
                rows,
                disagreement_tau=float(args.disagreement_tau),
                severe_error_delta=float(args.severe_delta),
            )
            _write_json_output(prof, args.output, fmt=(args.sub_format or args.format), subcommand=args.subcommand)
            return 0

        if args.subcommand == "cascade-gate":
            from rhombus.validation.universal_cascade import (
                decide_universal_cascade_batch,
                decide_universal_cascade_single,
                load_frozen_cascade_contract,
            )
            contract = load_frozen_cascade_contract(args.contract)
            raw = read_regular_bytes_bounded(args.input, max_bytes=MAX_INPUT_FILE_BYTES)
            parsed = _parse_strict_json_any(raw, max_bytes=MAX_INPUT_FILE_BYTES)
            if isinstance(parsed, dict) and "candidates" not in parsed and "items" not in parsed:
                res = decide_universal_cascade_single(
                    contract,
                    item_id=str(parsed.get("item_id") or parsed.get("candidate_id") or ""),
                    fast_score=parsed["fast_score"],
                    fast_uncertainty=parsed["fast_uncertainty"],
                    fast_valid=parsed.get("fast_valid", True),
                    slow_score=parsed.get("slow_score"),
                    slow_valid=parsed.get("slow_valid", True),
                    compact_digest=bool(args.compact_digest),
                )
            else:
                items = parsed["candidates"] if isinstance(parsed, dict) and "candidates" in parsed else (parsed["items"] if isinstance(parsed, dict) and "items" in parsed else parsed)
                res = decide_universal_cascade_batch(
                    contract, items, summary_only=bool(args.summary_only), compact_digest=bool(args.compact_digest or True)
                )
            _write_json_output(res, args.output, fmt=(args.sub_format or args.format), subcommand=args.subcommand)
            return 0

        if args.subcommand == "audit-trajectory":
            from rhombus.validation.physics_interceptor import audit_trajectory_stream_payload
            raw = read_regular_bytes_bounded(args.input_json, max_bytes=MAX_INPUT_FILE_BYTES)
            doc = _parse_strict_json_bytes(raw, max_bytes=MAX_INPUT_FILE_BYTES)
            res = audit_trajectory_stream_payload(doc)
            _write_json_output(res, args.output, fmt=(args.sub_format or args.format), subcommand=args.subcommand)
            return 0

        if args.subcommand == "audit-overlap-v2":
            from rhombus.validation.epistemic_qualification import audit_streaming_v2_overlap_files
            res = audit_streaming_v2_overlap_files(args.targets, args.source_jsonl)
            _write_json_output(res, args.output, fmt=(args.sub_format or args.format), subcommand=args.subcommand)
            return 0

        if args.subcommand == "qualify-vasp-neb":
            from rhombus.validation.epistemic_qualification import qualify_vasp_neb_bundle
            raw = read_regular_bytes_bounded(args.bundle_json, max_bytes=MAX_INPUT_FILE_BYTES)
            doc = _parse_strict_json_bytes(raw, max_bytes=MAX_INPUT_FILE_BYTES)
            res = qualify_vasp_neb_bundle(doc, force_threshold_eV_per_A=float(args.force_threshold))
            _write_json_output(res, args.output, fmt=(args.sub_format or args.format), subcommand=args.subcommand)
            return 0

        if args.subcommand == "sample-size-plan":
            from rhombus.validation.sample_size_planner import audit_fp_deerr_0212_release_readiness, audit_wbm_0228_release_readiness, plan_prospective_cohort_sample_size
            res = audit_wbm_0228_release_readiness(args.audit_0228) if args.audit_0228 is not None else (audit_fp_deerr_0212_release_readiness(args.audit_0212) if args.audit_0212 is not None else plan_prospective_cohort_sample_size(target_risk_alpha=float(args.alpha), confidence_delta=float(args.delta), expected_coverage=float(args.coverage), intraclass_correlation_rho=float(args.rho_icc)))
            _write_json_output(res, args.output, fmt=(args.sub_format or args.format), subcommand=args.subcommand)
            return 0

        if args.subcommand == "reproduce-paper":
            from rhombus.paper_repro import reproduce_paper_tables
            res = reproduce_paper_tables(args.repo_root, run_g0g1_live=not bool(args.skip_g0g1_live))
            _write_json_output(res, args.output, fmt=(args.sub_format or args.format), subcommand=args.subcommand)
            return 0

        if args.subcommand == "mcp-serve":
            from rhombus.tools.mcp_server import main as mcp_main

            fwd = list(args.mcp_args)
            if fwd and fwd[0] == "--":
                fwd = fwd[1:]
            mcp_main(fwd)
            return 0
    except Exception as exc:
        sys.stderr.write(
            json.dumps(
                {"operational_status": "ERROR", "error_type": type(exc).__name__, "message": str(exc)},
                ensure_ascii=True,
            )
            + "\n"
        )
        return 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
