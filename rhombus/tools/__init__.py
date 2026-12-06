"""Small, explicitly registered AI-facing Rhombus tool surface.

Tool calls are read-only until evidence and scientific execution contracts
individually authorize additional capabilities. No implicit legacy exports.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .evidence_manifest import ReadOnlyEvidenceManifestTools
from .evidence_query import ReadOnlyEvidenceTools, list_tool_specs
from .read_only_analysis import ReadOnlyAnalysisTools, list_analysis_tool_specs
from .task_proposal import DenyByDefaultTaskPlanner
from .task_status import ReadOnlyTaskStatusTools

if TYPE_CHECKING:
    from .selective_hop_decision import (
        ReadOnlySelectiveHopDecisionTools,
        list_selective_hop_tool_specs,
    )

__all__ = [
    "DenyByDefaultTaskPlanner",
    "ReadOnlyTaskStatusTools",
    "ReadOnlyEvidenceTools",
    "ReadOnlyEvidenceManifestTools",
    "ReadOnlyAnalysisTools",
    "ReadOnlySelectiveHopDecisionTools",
    "list_tool_specs",
    "list_analysis_tool_specs",
    "list_selective_hop_tool_specs",
    "ReadOnlyUniversalCascadeTools",
    "list_universal_cascade_tool_specs",
]


def __getattr__(name: str) -> Any:
    if name in ("ReadOnlySelectiveHopDecisionTools", "list_selective_hop_tool_specs"):
        from . import selective_hop_decision as _shd

        return getattr(_shd, name)
    if name in ("ReadOnlyUniversalCascadeTools", "list_universal_cascade_tool_specs"):
        from . import universal_cascade_mcp as _ucm

        return getattr(_ucm, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
