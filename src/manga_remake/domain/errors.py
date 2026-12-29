"""Typed pipeline errors and warning classification."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .types import PageId


class PipelineStage(str, Enum):
    """Canonical pipeline stages matching legacy `manga-core`."""

    SCAN = "scan"
    MATCH = "match"
    ALIGN = "align"
    SEGMENT = "segment"
    ENHANCE = "enhance"
    BLEND = "blend"
    EXPORT = "export"
    RENAME = "rename"
    CONFIG = "config"


class ErrorCode(str, Enum):
    """Canonical error codes matching legacy `manga-core`."""

    MISSING_MODEL = "missing_model"
    INVALID_SHAPE = "invalid_shape"
    INPUT_CHANGED = "input_changed"
    ALIGNMENT_FAILED = "alignment_failed"
    OUTPUT_CONFLICT = "output_conflict"
    CANCELLED = "cancelled"
    EXTERNAL_TOOL_FAILED = "external_tool_failed"
    INVALID_CONFIG = "invalid_config"
    IO = "io"
    OTHER = "other"


FATAL_BATCH_CODES = frozenset(
    {
        ErrorCode.MISSING_MODEL,
        ErrorCode.INVALID_SHAPE,
        ErrorCode.INVALID_CONFIG,
    }
)

WARN_ALIGN_NEEDS_REVIEW = "align.needs_review"
WARN_ALIGN_FALLBACK = "align.fallback"
WARN_MASK_EMPTY = "mask.empty"
WARN_MASK_EXCESSIVE_DIFF = "mask.excessive_diff"

_REVIEW_WARNINGS = frozenset(
    {
        WARN_ALIGN_NEEDS_REVIEW,
        WARN_ALIGN_FALLBACK,
        WARN_MASK_EMPTY,
        WARN_MASK_EXCESSIVE_DIFF,
        "overlay.no_layout",
        "overlay.poor_alignment",
    }
)


def warning_requires_review(code: str) -> bool:
    """Return True when a warning code requires manual review."""
    return (
        code in _REVIEW_WARNINGS
        or code.startswith("对齐需复核")
        or code.startswith("自动蒙版为空")
    )


@dataclass(frozen=True)
class EngineError(Exception):
    """Structured exception carrying stage, error code, optional page ID, and cause chain."""

    stage: PipelineStage
    code: ErrorCode
    message: str
    page_id: PageId | None = None
    source_chain: tuple[str, ...] = field(default_factory=tuple)

    def __str__(self) -> str:
        base = f"[{self.stage.value}:{self.code.value}] {self.message}"
        if self.page_id is not None:
            base += f" (page={self.page_id.source_root_id}:{self.page_id.relative_path})"
        if self.source_chain:
            base += " | caused by: " + " -> ".join(self.source_chain)
        return base

    def with_page_id(self, page_id: PageId) -> EngineError:
        """Return a copy annotated with the offending page identifier."""
        return EngineError(
            stage=self.stage,
            code=self.code,
            message=self.message,
            page_id=page_id,
            source_chain=self.source_chain,
        )

    def with_source(self, source: str) -> EngineError:
        """Return a copy with an appended causal description."""
        return EngineError(
            stage=self.stage,
            code=self.code,
            message=self.message,
            page_id=self.page_id,
            source_chain=(*self.source_chain, source),
        )

    def is_fatal_batch_error(self) -> bool:
        """Return True for errors that must abort the entire batch."""
        return self.code in FATAL_BATCH_CODES
