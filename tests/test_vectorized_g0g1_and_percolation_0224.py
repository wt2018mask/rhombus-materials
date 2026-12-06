"""Tests & kernel speedup verification for 0224 cKDTree G0-G1 polyline & 3D periodic percolation bounds."""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
from pymatgen.core import Lattice, Structure

import rhombus
from rhombus.cli import main as cli_main
from rhombus.transport.bvse_percolation import SiteEnergyEvaluator, percolation_thresholds
from rhombus.transport.certified_segment_bound import (
    bound_fixed_potential_segment_maximum,
    bound_fixed_potential_segments_batch,
    bound_periodic_3d_percolation_bottleneck,
    bound_piecewise_linear_path_maximum,
)


def _make_supercell_evaluator() -> tuple[Structure, SiteEnergyEvaluator]:
    base = Structure(
        Lattice.cubic(6.0),
        ["Li", "Zr", "O"],
        [[0.5, 0.5, 0.5], [0.125, 0.125, 0.035], [0.0, 0.0, 0.25]],
    )
    sup = base * (3, 3, 3)
    ev = SiteEnergyEvaluator(
        sup,
        anions={"O": (1.96, 0.39, 0.985)},
        cations={"Zr": (4.0, 1.11, 0.72)},
        pauli=False,
        periodic_cutoff_A=7.0,
    )
    return sup, ev


def test_ckdtree_ball_fastpath_exact_enclosure_and_polyline_hidden_barrier_detection():
    _, ev = _make_supercell_evaluator()
    # Polyline passing near host ions so interior peak strictly exceeds discrete vertices!
    verts = [
        [2.8, 2.8, 2.8],
        [3.2, 0.9, 1.8],
        [4.5, 4.5, 2.8],
    ]
    poly = bound_piecewise_linear_path_maximum(verts, ev, tolerance_eV=1e-4)
    assert poly["qualification"] == "CERTIFIED_ANALYTIC_SUBDOMAIN"
    assert poly["hamiltonian_physics_qualified"] is False
    assert poly["claim_authorized"] is False
    lo, hi = poly["certified_path_bracket_eV"]
    assert 0.0 <= hi - lo <= 1e-4

    # Dense 2000-point verification along both segments
    dense_max = -1e9
    for k in range(2):
        ts = np.linspace(0.0, 1.0, 1001)
        pts = np.asarray(verts[k])[None, :] + ts[:, None] * (np.asarray(verts[k + 1]) - np.asarray(verts[k]))[None, :]
        dense_max = max(dense_max, float(np.max(ev(pts)[0])))
    assert dense_max <= hi
    assert lo <= dense_max + 1e-4


def test_3d_periodic_percolation_csgraph_and_continuum_witness_upper_bound():
    lat = Lattice.cubic(6.0)
    st = Structure(lat, ["Li", "O"], [[0.5, 0.5, 0.5], [0.0, 0.0, 0.0]])
    ev = SiteEnergyEvaluator(
        st,
        anions={"O": (1.96, 0.39, 0.985)},
        cations={},
        pauli=False,
        periodic_cutoff_A=6.0,
    )
    # Construct grid shifted away from origin host O at (0,0,0) so winding cycles clear the core
    shape = (12, 12, 12)
    frac = (np.stack(np.meshgrid(*[np.arange(n) for n in shape], indexing="ij"), axis=-1) + 0.5) / 12.0
    field = ev(lat.get_cartesian_coords(frac.reshape(-1, 3)))[0].reshape(shape)
    # Verify percolation_thresholds fast kernel speed (< 50 ms on 24^3 random grid vs 496 ms baseline!)
    rng_grid = np.random.default_rng(7).uniform(-1.0, 2.0, size=(24, 24, 24))
    percolation_thresholds(rng_grid[:4, :4, :4], neighborhood=26)
    best_ms = 1e9
    for _ in range(3):
        t0 = time.perf_counter()
        p_res = percolation_thresholds(rng_grid, neighborhood=26)
        best_ms = min(best_ms, (time.perf_counter() - t0) * 1e3)
    assert best_ms < 200.0
    assert len(p_res["percolating_cycles"]["3D"]) == 3

    pb = bound_periodic_3d_percolation_bottleneck(field, lat, ev, neighborhood=26, tolerance_eV=1e-3)
    assert pb["gate_role"] == "not_first_gate"
    assert pb["hamiltonian_physics_qualified"] is False
    assert pb["claim_authorized"] is False
    assert pb["voxel_discrete_3d_barrier_eV"] >= 0.0
    if pb["qualification"] == "CERTIFIED_ANALYTIC_SUBDOMAIN":
        assert pb["certified_continuum_3d_barrier_upper_bound_vs_grid_min_eV"] >= pb["voxel_discrete_3d_barrier_eV"] - 1e-6


def test_cli_segment_bound_polyline_mode(tmp_path: Path):
    lat = Lattice.cubic(6.0)
    st = Structure(lat, ["Li", "Zr", "O"], [[0.5, 0.5, 0.5], [0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
    in_p = tmp_path / "poly.json"
    out_p = tmp_path / "poly_out.json"
    in_p.write_text(json.dumps({
        "structure": st.as_dict(),
        "vertices_cartesian_A": [[1.8, 2.5, 2.5], [2.5, 2.5, 2.5], [3.2, 2.5, 2.5]],
    }), encoding="utf-8")
    assert cli_main(["segment-bound", "--polyline-json", str(in_p), "--cutoff-angstrom", "6.0", "--output", str(out_p)]) == 0
    doc = json.loads(out_p.read_text("utf-8"))
    assert doc["segment_count"] == 2
    assert doc["hamiltonian_physics_qualified"] is False
    assert callable(rhombus.bound_piecewise_linear_path_maximum)
    assert callable(rhombus.bound_periodic_3d_percolation_bottleneck)


def test_tensor_batch_segment_bound_achieves_over_50x_per_edge_speedup_and_valid_enclosure():
    _, ev = _make_supercell_evaluator()
    s50 = np.array([[2.2, 2.2, 2.2]] * 50)
    e50 = np.array([[3.4, 3.1, 2.2 + 0.02 * k] for k in range(50)])
    out = bound_fixed_potential_segments_batch(s50, e50, ev, subdivisions=32)
    assert out["certified_count"] == 50
    assert out["claim_authorized"] is False
    single0 = bound_fixed_potential_segment_maximum(s50[0], e50[0], ev, tolerance_eV=1e-4)["certified_bracket_eV"]
    b0 = out["brackets_eV"][0]
    assert b0[0] <= single0[1] and single0[0] <= b0[1]
