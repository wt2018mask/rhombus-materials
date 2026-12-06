"""Synthetic discrete-profile semantics; no trajectory or target IO."""
from __future__ import annotations
import math


def inspect_profile(energies):
    if type(energies) not in (list, tuple) or not 3 <= len(energies) <= 10000:
        raise ValueError("PROFILE_SIZE_INVALID")
    try:
        valid = all(type(x) in (int, float) and math.isfinite(x) for x in energies)
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError("PROFILE_ENERGY_INVALID")
    lo, hi = min(energies), max(energies)
    try:
        if not math.isfinite(hi - lo):
            raise ValueError("PROFILE_RANGE_INVALID")
    except OverflowError as exc:
        raise ValueError("PROFILE_RANGE_INVALID") from exc
    minima = [i for i, x in enumerate(energies) if x == lo]
    maxima = [i for i, x in enumerate(energies) if x == hi]
    return {"span_eV": hi - lo, "forward_discrete_eV": hi - energies[0],
            "reverse_discrete_eV": hi - energies[-1],
            "reaction_delta_eV": energies[-1] - energies[0],
            "minimum_indices": minima, "maximum_indices": maxima,
            "endpoint_degenerate": energies[0] == energies[-1],
            "interior_peak": any(0 < i < len(energies) - 1 for i in maxima),
            "minimum_at_endpoint": 0 in minima or len(energies)-1 in minima,
            "span_excess_eV": min(energies[0], energies[-1]) - lo,
            "interpretation": "DISCRETE_PROFILE_ONLY_NOT_CONTINUOUS_NEB_OR_CONDUCTIVITY"}
