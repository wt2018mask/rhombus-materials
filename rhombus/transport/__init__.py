"""Vectorized fixed-potential segment bounds & 3D periodic homology percolation."""
from __future__ import annotations
from typing import Any

__all__ = [
    "SiteEnergyEvaluator",
    "percolation_thresholds",
    "bound_fixed_potential_segment_maximum",
    "bound_fixed_potential_segments_batch",
    "bound_piecewise_linear_path_maximum",
    "bound_periodic_3d_percolation_bottleneck",
    "reproduce_diagonal_edge_counterexample",
]


def __getattr__(name: str) -> Any:
    if name in ("SiteEnergyEvaluator", "percolation_thresholds"):
        from . import bvse_percolation
        return getattr(bvse_percolation, name)
    if name in __all__:
        from . import certified_segment_bound
        return getattr(certified_segment_bound, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
