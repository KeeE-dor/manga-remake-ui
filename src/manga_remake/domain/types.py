"""Immutable domain data contracts with strict geometry and ownership invariants."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .errors import EngineError, ErrorCode, PipelineStage


def as_readonly_view(arr: NDArray[Any]) -> NDArray[Any]:
    """Return a zero-copy read-only NumPy view without duplicating large buffers."""
    view = arr.view()
    view.flags.writeable = False
    return view


def _snapshot(arr: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Own immutable bytes at the project boundary, sharing them across revisions."""
    owner = arr
    while isinstance(owner, np.ndarray):
        owner = owner.base
    if isinstance(owner, bytes):
        return arr
    return np.frombuffer(arr.tobytes(order="C"), dtype=arr.dtype).reshape(arr.shape)


def _require_rgb_u8(arr: NDArray[Any], name: str, stage: PipelineStage) -> NDArray[np.uint8]:
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.dtype != np.uint8:
        raise EngineError(
            stage,
            ErrorCode.INVALID_SHAPE,
            f"{name} must be uint8[H,W,3], got shape={arr.shape} dtype={arr.dtype}",
        )
    return as_readonly_view(arr)


def _require_mask_u8(
    arr: NDArray[Any],
    name: str,
    expected_shape: tuple[int, int],
    stage: PipelineStage,
) -> NDArray[np.uint8]:
    if arr.ndim != 2 or arr.shape != expected_shape or arr.dtype != np.uint8:
        raise EngineError(
            stage,
            ErrorCode.INVALID_SHAPE,
            f"{name} must be uint8{expected_shape}, got shape={arr.shape} dtype={arr.dtype}",
        )
    return as_readonly_view(arr)


def _require_bool_2d(
    arr: NDArray[Any],
    name: str,
    expected_shape: tuple[int, int],
    stage: PipelineStage,
) -> NDArray[np.bool_]:
    if arr.ndim != 2 or arr.shape != expected_shape or arr.dtype != np.bool_:
        raise EngineError(
            stage,
            ErrorCode.INVALID_SHAPE,
            f"{name} must be bool{expected_shape}, got shape={arr.shape} dtype={arr.dtype}",
        )
    return as_readonly_view(arr)


class CropRegion(str, Enum):
    FULL = "full"
    RIGHT_HALF = "right_half"
    LEFT_HALF = "left_half"


class ReadingDirection(str, Enum):
    RIGHT_TO_LEFT = "right_to_left"
    LEFT_TO_RIGHT = "left_to_right"


class CoordinateSpace(str, Enum):
    NATIVE_TOP = "native_top"
    BASE_ALIGNED = "base_aligned"
    MODEL_GRID = "model_grid"


@dataclass(frozen=True)
class RoiBox:
    """Half-open `[y0, y1) x [x0, x1)` region in pixel coordinates."""

    y0: int
    y1: int
    x0: int
    x1: int

    def validate(self, image_shape: tuple[int, int]) -> None:
        h, w = image_shape
        if self.y0 < 0 or self.x0 < 0 or self.y1 <= self.y0 or self.x1 <= self.x0:
            raise EngineError(
                PipelineStage.SEGMENT,
                ErrorCode.INVALID_SHAPE,
                f"ROI box must satisfy 0<=y0<y1 and 0<=x0<x1, got {self}",
            )
        if self.y1 > h or self.x1 > w:
            raise EngineError(
                PipelineStage.SEGMENT,
                ErrorCode.INVALID_SHAPE,
                f"ROI box {self} exceeds image bounds ({h}, {w})",
            )

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    def to_slices(self) -> tuple[slice, slice]:
        return slice(self.y0, self.y1), slice(self.x0, self.x1)

    @classmethod
    def from_xywh(cls, x: int, y: int, w: int, h: int) -> RoiBox:
        return cls(y0=y, y1=y + h, x0=x, x1=x + w)


@dataclass(frozen=True)
class PageId:
    """Stable identity derived from source root, relative path, and crop region."""

    source_root_id: str
    relative_path: str
    region: CropRegion = CropRegion.FULL


@dataclass(frozen=True)
class PageRef:
    """Immutable page metadata carried through matching and pipeline stages."""

    source_root_id: str
    relative_path: str
    display_name: str
    content_fingerprint: str
    region: CropRegion = CropRegion.FULL
    path: Path | None = None

    @property
    def page_id(self) -> PageId:
        return PageId(self.source_root_id, self.relative_path, self.region)


class MatchSource(str, Enum):
    AUTO = "auto"
    MANUAL = "manual"
    BY_ORDER = "by_order"


class MatchStatus(str, Enum):
    CONFIRMED = "confirmed"
    NEEDS_REVIEW = "needs_review"
    UNMATCHED = "unmatched"
    REJECTED = "rejected"


@dataclass(frozen=True)
class MatchCandidate:
    page_id: PageId
    score: float


@dataclass(frozen=True)
class PairDecision:
    """Immutable pairing decision between a raw page and an optional matched top page."""

    raw_page: PageId
    matched_page: PageId | None
    source: MatchSource
    status: MatchStatus
    score: float | None = None
    second_best_gap: float | None = None
    candidates: tuple[MatchCandidate, ...] = field(default_factory=tuple)
    reason: str | None = None
    locked: bool = False
    excluded: bool = False

    def __post_init__(self) -> None:
        if self.source == MatchSource.MANUAL and (self.score is not None or not self.locked):
            raise EngineError(
                PipelineStage.MATCH,
                ErrorCode.INVALID_CONFIG,
                "manual PairDecision must have score=None and locked=True",
            )
        if self.source == MatchSource.BY_ORDER and (self.score is not None or self.locked):
            raise EngineError(
                PipelineStage.MATCH,
                ErrorCode.INVALID_CONFIG,
                "by_order PairDecision must have score=None and locked=False",
            )

    @classmethod
    def auto(
        cls,
        raw_page: PageId,
        matched_page: PageId | None,
        score: float | None,
        candidates: tuple[MatchCandidate, ...] = (),
        status: MatchStatus = MatchStatus.CONFIRMED,
        reason: str | None = None,
        second_best_gap: float | None = None,
    ) -> PairDecision:
        return cls(
            raw_page=raw_page,
            matched_page=matched_page,
            source=MatchSource.AUTO,
            status=status,
            score=score,
            second_best_gap=second_best_gap,
            candidates=tuple(candidates),
            reason=reason,
            locked=False,
        )

    @classmethod
    def manual(
        cls,
        raw_page: PageId,
        matched_page: PageId | None,
        status: MatchStatus = MatchStatus.CONFIRMED,
        reason: str | None = None,
    ) -> PairDecision:
        return cls(
            raw_page=raw_page,
            matched_page=matched_page,
            source=MatchSource.MANUAL,
            status=status,
            score=None,
            locked=True,
            reason=reason,
        )

    @classmethod
    def by_order(
        cls,
        raw_page: PageId,
        matched_page: PageId | None,
        reason: str | None = None,
    ) -> PairDecision:
        status = MatchStatus.NEEDS_REVIEW if matched_page is not None else MatchStatus.UNMATCHED
        return cls(
            raw_page=raw_page,
            matched_page=matched_page,
            source=MatchSource.BY_ORDER,
            status=status,
            score=None,
            locked=False,
            reason=reason,
        )


class LayoutClass(IntEnum):
    TEXT = 0
    EFFECT = 1
    BUBBLE = 2
    PANEL = 3


@dataclass(frozen=True)
class LayoutObject:
    cls: LayoutClass
    roi: RoiBox
    local_mask: NDArray[np.uint8] | None = None

    def validate(self, image_shape: tuple[int, int]) -> None:
        self.roi.validate(image_shape)
        if self.local_mask is None:
            return
        expected = (self.roi.height, self.roi.width)
        ro = _require_mask_u8(self.local_mask, "local_mask", expected, PipelineStage.SEGMENT)
        object.__setattr__(self, "local_mask", ro)


@dataclass(frozen=True)
class LayoutEvidence:
    """Detected layout objects anchored to an explicit coordinate space and image shape."""

    target: str
    coord_space: CoordinateSpace
    image_shape: tuple[int, int]
    objects: tuple[LayoutObject, ...]
    input_fingerprint: str

    def __post_init__(self) -> None:
        if self.target not in ("base", "top"):
            raise EngineError(
                PipelineStage.SEGMENT,
                ErrorCode.INVALID_CONFIG,
                f"LayoutEvidence.target must be 'base' or 'top', got {self.target!r}",
            )
        if len(self.image_shape) != 2 or min(self.image_shape) < 1:
            raise EngineError(
                PipelineStage.SEGMENT,
                ErrorCode.INVALID_SHAPE,
                f"LayoutEvidence.image_shape must be positive (H, W), got {self.image_shape}",
            )
        for obj in self.objects:
            obj.validate(self.image_shape)


@dataclass(frozen=True)
class StageReport:
    """Structured per-stage execution report containing zero pixel data."""

    page_id: PageId | None
    stage: PipelineStage
    requested_algorithm: str
    actual_algorithm: str
    device: str
    elapsed_ms: float
    warning_codes: tuple[str, ...] = field(default_factory=tuple)
    fallback_reason: str | None = None
    cache_hit: bool = False
    simulated: bool = False
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AlignResult:
    """Aligned top RGB image in `BASE_ALIGNED` space with boolean valid mask."""

    aligned_top: NDArray[np.uint8]
    valid_mask: NDArray[np.bool_]
    transform_direction: str
    route: str
    coord_space: CoordinateSpace = CoordinateSpace.BASE_ALIGNED
    warped_prior: NDArray[np.uint8] | None = None
    metrics: dict[str, float] = field(default_factory=dict)
    report: StageReport | None = None

    def __post_init__(self) -> None:
        if self.coord_space != CoordinateSpace.BASE_ALIGNED:
            raise EngineError(
                PipelineStage.ALIGN,
                ErrorCode.INVALID_SHAPE,
                f"AlignResult must be in BASE_ALIGNED space, got {self.coord_space}",
            )
        top_ro = _require_rgb_u8(self.aligned_top, "aligned_top", PipelineStage.ALIGN)
        hw = (top_ro.shape[0], top_ro.shape[1])
        valid_ro = _require_bool_2d(self.valid_mask, "valid_mask", hw, PipelineStage.ALIGN)
        object.__setattr__(self, "aligned_top", top_ro)
        object.__setattr__(self, "valid_mask", valid_ro)
        if self.warped_prior is not None:
            wp_ro = _require_mask_u8(self.warped_prior, "warped_prior", hw, PipelineStage.ALIGN)
            object.__setattr__(self, "warped_prior", wp_ro)


@dataclass(frozen=True)
class MaskResult:
    """Mask stage output keeping `None` distinct from an all-zero mask."""

    coverage_mask: NDArray[np.uint8] | None
    text_mask: NDArray[np.uint8] | None
    oob_mask: NDArray[np.uint8] | None
    source: str
    expected_shape: tuple[int, int]
    report: StageReport | None = None

    def __post_init__(self) -> None:
        for attr in ("coverage_mask", "text_mask", "oob_mask"):
            arr = getattr(self, attr)
            if arr is not None:
                ro = _require_mask_u8(arr, attr, self.expected_shape, PipelineStage.SEGMENT)
                object.__setattr__(self, attr, ro)


@dataclass(frozen=True)
class PageLayers:
    """Immutable page layer bundle passed into blending and export."""

    base: NDArray[np.uint8]
    top: NDArray[np.uint8]
    mask: NDArray[np.uint8] | None
    review_text: NDArray[np.uint8] | None = None
    flattened: NDArray[np.uint8] | None = None
    reports: tuple[StageReport, ...] = field(default_factory=tuple)
    edit_version: int = 0
    edit_document_id: str | None = field(default=None, compare=False, repr=False)

    def __post_init__(self) -> None:
        self.validate_geometry()

    def validate_geometry(self) -> None:
        base_ro = _require_rgb_u8(self.base, "base", PipelineStage.BLEND)
        top_ro = _require_rgb_u8(self.top, "top", PipelineStage.BLEND)
        if base_ro.shape != top_ro.shape:
            raise EngineError(
                PipelineStage.BLEND,
                ErrorCode.INVALID_SHAPE,
                f"base shape {base_ro.shape} != top shape {top_ro.shape}",
            )
        hw = (base_ro.shape[0], base_ro.shape[1])
        object.__setattr__(self, "base", _snapshot(base_ro))
        object.__setattr__(self, "top", _snapshot(top_ro))
        if self.mask is not None:
            mask_ro = _require_mask_u8(self.mask, "mask", hw, PipelineStage.BLEND)
            object.__setattr__(self, "mask", _snapshot(mask_ro))
        if self.review_text is not None:
            rt_ro = _require_mask_u8(self.review_text, "review_text", hw, PipelineStage.SEGMENT)
            object.__setattr__(self, "review_text", _snapshot(rt_ro))
        if self.flattened is not None:
            flat_ro = _require_rgb_u8(self.flattened, "flattened", PipelineStage.BLEND)
            if flat_ro.shape != base_ro.shape:
                raise EngineError(
                    PipelineStage.BLEND,
                    ErrorCode.INVALID_SHAPE,
                    f"flattened shape {flat_ro.shape} != base shape {base_ro.shape}",
                )
            object.__setattr__(self, "flattened", _snapshot(flat_ro))


class PageBusinessStatus(str, Enum):
    COMPLETED = "completed"
    NEEDS_REVIEW = "needs_review"
    FAILED = "failed"
    CANCELLED = "cancelled"
    UNPAIRED = "unpaired"
    EXCLUDED = "excluded"
    REUSED = "reused"


@dataclass(frozen=True)
class VersionGuard:
    """Monotonic identity guard rejecting stale async/worker commits."""

    job_id: str
    page_version: int
    edit_version: int

    def matches(self, other: VersionGuard) -> bool:
        return (
            self.job_id == other.job_id
            and self.page_version == other.page_version
            and self.edit_version == other.edit_version
        )


@dataclass(frozen=True)
class PageOutcome:
    """Terminal result of running one page through the pipeline."""

    page_id: PageId
    status: PageBusinessStatus
    guard: VersionGuard
    reports: tuple[StageReport, ...] = field(default_factory=tuple)
    layers: PageLayers | None = None
    error: EngineError | None = None
    warnings: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class BatchSummary:
    """Conservation-checked counts across all seven terminal page statuses."""

    total: int
    completed: int = 0
    needs_review: int = 0
    failed: int = 0
    cancelled: int = 0
    unpaired: int = 0
    excluded: int = 0
    reused: int = 0

    def accounted(self) -> int:
        return (
            self.completed
            + self.needs_review
            + self.failed
            + self.cancelled
            + self.unpaired
            + self.excluded
            + self.reused
        )

    def is_balanced(self) -> bool:
        return self.total == self.accounted()

    def validate(self) -> None:
        if not self.is_balanced():
            raise EngineError(
                PipelineStage.CONFIG,
                ErrorCode.INVALID_CONFIG,
                f"BatchSummary unbalanced: total={self.total} != accounted={self.accounted()}",
            )

    @classmethod
    def from_outcomes(cls, outcomes: list[PageOutcome] | tuple[PageOutcome, ...]) -> BatchSummary:
        counts: dict[PageBusinessStatus, int] = {status: 0 for status in PageBusinessStatus}
        for outcome in outcomes:
            counts[outcome.status] += 1
        return cls(
            total=len(outcomes),
            completed=counts[PageBusinessStatus.COMPLETED],
            needs_review=counts[PageBusinessStatus.NEEDS_REVIEW],
            failed=counts[PageBusinessStatus.FAILED],
            cancelled=counts[PageBusinessStatus.CANCELLED],
            unpaired=counts[PageBusinessStatus.UNPAIRED],
            excluded=counts[PageBusinessStatus.EXCLUDED],
            reused=counts[PageBusinessStatus.REUSED],
        )
