"""Tests for 0226 streaming v2 composition-bucket overlap audit & bidirectional LCLIMB=.TRUE. VASP qualification."""
from __future__ import annotations

import gzip
import json
from pathlib import Path

from pymatgen.core import Lattice, Structure
import pytest

import rhombus
from rhombus.cli import main as cli_main
from rhombus.validation.epistemic_qualification import (
    audit_streaming_v2_overlap_files,
    qualify_vasp_neb_bundle,
)


def _mock_outcar(*, toten: float, li_x: float, max_fx: float, scf_ok: bool = True) -> str:
    scf_line = " aborting loop because EDIFF is reached" if scf_ok else " WARNING: electronic loop unconverged"
    return (
        f" VASP 6.4.2\n{scf_line}\n"
        f"  free  energy   TOTEN  =      {toten:.6f} eV\n\n"
        " POSITION                                       TOTAL-FORCE (eV/Angst)\n"
        " -----------------------------------------------------------------------------------\n"
        f"      {li_x:.5f}      2.50000      2.50000        {max_fx:.5f}      0.00200     -0.00100\n"
        "      0.00000      0.00000      0.00000       -0.00100      0.00100      0.00000\n"
        " -----------------------------------------------------------------------------------\n"
    )


def test_streaming_v2_catches_supercell_overlap_missed_by_v1_and_rejects_sqlite(tmp_path: Path):
    # Target has 2x2x2 supercell (16 sites) while source training stream has primitive 1x1x1 cell (2 sites)!
    # Legacy v1 site-count bucket would MISS this completely; v2 reduced-composition bucket catches it!
    prim = Structure(Lattice.cubic(4.02), ["Li", "F"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    sup_222 = (prim * (2, 2, 2)).copy()
    sup_222.apply_strain(0.005)
    other_clean = Structure(Lattice.cubic(5.10), ["Li", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]])

    t_json = tmp_path / "targets.json"
    t_json.write_text(json.dumps({
        "records": [
            {"record_id": "t-supercell-lif", "structure": sup_222.as_dict(), "energy_total_eV": -99.0},
            {"record_id": "t-unseen-licl", "structure": other_clean.as_dict(), "energy_total_eV": -50.0},
        ]
    }), encoding="utf-8")

    s_gz = tmp_path / "source_stream.jsonl.gz"
    lines = [
        json.dumps({"frame_id": "mp-lif-prim", "structure": prim.as_dict(), "dft_energy_eV": -12.3}) + "\n",
    ]
    s_gz.write_bytes(gzip.compress("".join(lines).encode("utf-8")))

    rep = audit_streaming_v2_overlap_files(t_json, s_gz)
    assert rep["target_energies_read"] is False
    assert rep["scrubbed_energy_field_count"] == 3
    assert rep["protocols"]["legacy_v1_site_count_prefilter_used"] is False
    assert rep["targets"]["t-supercell-lif"]["status"] == "NEAR_DUPLICATE_SUPERCELL_OR_LATTICE_MATCH"
    assert rep["targets"]["t-supercell-lif"]["source_sites"] == 2
    assert rep["targets"]["t-supercell-lif"]["target_sites"] == 16
    assert rep["targets"]["t-unseen-licl"]["status"] == "ZERO_OBSERVED_MATCH_IN_STREAM"
    assert rep["training_non_exposure_proven"] is False
    assert rep["claim_authorized"] is False

    # Unauthorized v1 SQLite path MUST be rejected fail-closed!
    v1_db = tmp_path / "salex_v1_site_count.sqlite"
    v1_db.write_bytes(b"SQLite format 3\x00")
    with pytest.raises(ValueError, match="LEGACY_V1_SITE_COUNT_INDEX_FORBIDDEN"):
        audit_streaming_v2_overlap_files(t_json, v1_db)


def test_bidirectional_vasp_lclimb_negative_and_positive_qualification_and_cli(tmp_path: Path):
    img0 = _mock_outcar(toten=-50.000, li_x=0.50, max_fx=0.012)
    img1_converged_saddle = _mock_outcar(toten=-49.580, li_x=1.75, max_fx=0.018)
    img1_unconverged_force = _mock_outcar(toten=-49.580, li_x=1.75, max_fx=0.240)
    img2 = _mock_outcar(toten=-49.995, li_x=3.00, max_fx=0.010)

    # 1) NEGATIVE A: Regular NEB (`LCLIMB = .FALSE.`) -> DISQUALIFIED even when forces look tiny!
    neg_no_ci = qualify_vasp_neb_bundle({
        "pathway_id": "neg-regular-neb",
        "incar_text": "SYSTEM = Li hop\nIMAGES = 1\nLCLIMB = .FALSE.\nENCUT = 520\n",
        "image_outcars": [img0, img1_converged_saddle, img2],
    })
    assert neg_no_ci["observable_qualification"]["CONVERGED_DFT_NEB_FORWARD_BARRIER"].startswith("DISQUALIFIED:")
    assert "MISSING_LCLIMB_TRUE_IN_INCAR" in neg_no_ci["disqualification_reasons"]
    assert neg_no_ci["converged_ci_neb_forward_barrier_eV"] is None
    assert neg_no_ci["directional_discrete_barrier_proxy_eV"] == 0.42
    assert neg_no_ci["claim_authorized"] is False

    # 2) NEGATIVE B: `LCLIMB = .TRUE.` but raw saddle force 0.240 > 0.05 eV/A -> DISQUALIFIED!
    neg_force = qualify_vasp_neb_bundle({
        "pathway_id": "neg-high-saddle-force",
        "incar_text": "IMAGES = 1\nLCLIMB = .TRUE.\n",
        "image_outcars": [img0, img1_unconverged_force, img2],
    })
    assert "SADDLE_RAW_FORCE_EXCEEDS_THRESHOLD" in neg_force["disqualification_reasons"]
    assert neg_force["converged_ci_neb_forward_barrier_eV"] is None

    # 3) POSITIVE: `LCLIMB = .TRUE.` + all SCF converged + interior saddle + raw force 0.018 <= 0.05 eV/A!
    pos_bundle = {
        "pathway_id": "pos-ci-neb-verified",
        "incar_text": "SYSTEM = Verified CI-NEB\nIMAGES = 1 # one climbing image\nLCLIMB = .TRUE.\nENCUT = 520\n",
        "image_outcars": [img0, img1_converged_saddle, img2],
    }
    pos = qualify_vasp_neb_bundle(pos_bundle)
    assert pos["disqualification_reasons"] == []
    assert pos["observable_qualification"]["CONVERGED_DFT_NEB_FORWARD_BARRIER"] == "CANDIDATE_ADMISSIBLE_PENDING_TRUSTED_REVIEW"
    assert pos["converged_ci_neb_forward_barrier_eV"] == 0.42
    # Still never auto-authorizes scientific PASS without out-of-band TrustedReview!
    assert pos["trusted_review_attached"] is False
    assert pos["claim_authorized"] is False
    assert pos["scientific_status"] == "SCIENTIFIC_NO_GO_ABSTAIN"

    # 4) CLI `rhombus qualify-vasp-neb` with JSON & Markdown output
    b_p = tmp_path / "vasp_bundle.json"
    out_p = tmp_path / "vasp_qual.json"
    b_p.write_text(json.dumps(pos_bundle), encoding="utf-8")
    assert cli_main(["qualify-vasp-neb", str(b_p), "--output", str(out_p)]) == 0
    cli_doc = json.loads(out_p.read_text("utf-8"))
    assert cli_doc["converged_ci_neb_forward_barrier_eV"] == 0.42
    assert callable(rhombus.qualify_vasp_neb_bundle)
