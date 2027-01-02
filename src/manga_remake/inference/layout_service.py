"""Direct Python layout & RoMa inference service reusing `manga_remake.layout`."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any, Callable

import numpy as np

from ..domain.errors import EngineError, ErrorCode, PipelineStage
from ..domain.types import CoordinateSpace, LayoutClass, LayoutEvidence, LayoutObject, RoiBox
from ..pipeline.stage import CancelToken
from .device import emit_inference_log, normalize_requested_device
from .manifest import resolve_models_dir


@dataclass(frozen=True)
class LayoutPageResult:
    """Result of one `run_layout_page` call matching KHL1 response semantics."""

    top: np.ndarray
    mask: np.ndarray
    text: np.ndarray
    gpu_flag: int
    raw_objs: int
    top_objs: int
    route: str
    actual_device: str
    elapsed_ms: int
    log_metrics: dict[str, Any]


def _groups_to_layout_evidence(
    groups: list[list[tuple[np.ndarray, tuple[int, int, int, int]]]],
    image_shape: tuple[int, int],
    target: str,
    coord_space: CoordinateSpace,
    input_fingerprint: str,
) -> LayoutEvidence:
    """Convert 4-class ROI mask groups `(TEXT=0, EFFECT=1, BUBBLE=2, PANEL=3)` to `LayoutEvidence`."""
    if len(groups) != 4:
        raise EngineError(
            PipelineStage.SEGMENT,
            ErrorCode.INVALID_SHAPE,
            f"expected 4 layout class groups, got {len(groups)}",
        )
    objects: list[LayoutObject] = []
    for cls_idx in (0, 1, 2, 3):
        layout_cls = LayoutClass(cls_idx)
        for sub_mask, bbox in groups[cls_idx]:
            y0, y1, x0, x1 = (int(v) for v in bbox)
            roi = RoiBox(y0=y0, y1=y1, x0=x0, x1=x1)
            local_u8 = (np.asarray(sub_mask) > 0).astype(np.uint8) * 255
            objects.append(LayoutObject(cls=layout_cls, roi=roi, local_mask=local_u8))
    return LayoutEvidence(
        target=target,
        coord_space=coord_space,
        image_shape=image_shape,
        objects=tuple(objects),
        input_fingerprint=input_fingerprint,
    )


def _validate_roma_outputs(warp: np.ndarray, confidence: np.ndarray) -> None:
    warp_arr = np.asarray(warp)
    conf_arr = np.asarray(confidence)
    if warp_arr.ndim != 3 or warp_arr.shape[-1] != 2:
        raise EngineError(
            PipelineStage.ALIGN,
            ErrorCode.INVALID_SHAPE,
            f"RoMa warp must have shape (H, W, 2), got {warp_arr.shape}",
        )
    if conf_arr.ndim != 2 or conf_arr.shape != warp_arr.shape[:2]:
        raise EngineError(
            PipelineStage.ALIGN,
            ErrorCode.INVALID_SHAPE,
            f"RoMa confidence must match warp (H, W)={warp_arr.shape[:2]}, got {conf_arr.shape}",
        )
    if not np.isfinite(warp_arr).all() or not np.isfinite(conf_arr).all():
        raise EngineError(
            PipelineStage.ALIGN,
            ErrorCode.INVALID_SHAPE,
            "RoMa warp/confidence contains non-finite values",
        )


def _align_page_top(
    align_mod: Any,
    opts: dict[str, Any],
    base: np.ndarray,
    top: np.ndarray,
    raw: list[Any],
    root: Path,
    detector: Any,
    run_roma: bool,
    w: int,
    h: int,
    top_prior: np.ndarray | None,
    *,
    device_override: str | None = None,
    allow_cpu_fallback: bool = True,
    roma_loader: Callable[[Path], Any] | None = None,
    runtime_state: Any = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any], int, np.ndarray | None]:
    if not run_roma:
        interp = align_mod._interp_flag(opts["resample_filter"])
        if top_prior is None:
            aligned, in_bounds = align_mod._center_resize_with_bounds(top, w, h, interp)
            warped_p = None
        else:
            aligned, in_bounds, warped_p = align_mod._center_resize_with_bounds(
                top, w, h, interp, top_prior=top_prior
            )
        metrics = {
            "mode": "identity" if in_bounds.all() else "center_resize",
            "p90_res": 0.0,
            "grad_before": 0.0,
            "grad_after": 0.0,
            "panel_hits": 0,
            "in_bounds_pct": round(float(in_bounds.mean()) * 100.0, 2),
        }
        return aligned, in_bounds, metrics, 0, warped_p

    t1 = time.perf_counter()
    refine_kwargs: dict[str, Any] = {
        "detector": detector,
        "options": opts,
        "return_bounds": True,
        "device_override": device_override,
        "allow_cpu_fallback": allow_cpu_fallback,
        "roma_loader": roma_loader,
        "runtime_state": runtime_state,
    }
    if top_prior is not None:
        refine_kwargs["top_prior"] = top_prior
    ref_res = align_mod.refine(base, top, raw, root, **refine_kwargs)
    roma_ms = round((time.perf_counter() - t1) * 1000)
    if isinstance(ref_res, tuple):
        aligned, in_bounds, metrics = ref_res[0], ref_res[1], ref_res[2]
        warped_p = ref_res[3] if len(ref_res) >= 4 else align_mod._resize_prior_fallback(top_prior, w, h)
        return aligned, in_bounds, metrics, roma_ms, warped_p
    metrics = {
        "mode": "mock",
        "p90_res": 0.0,
        "grad_before": 0.0,
        "grad_after": 0.0,
        "panel_hits": 0,
        "in_bounds_pct": 100.0,
    }
    in_bounds = np.ones((h, w), dtype=bool)
    warped_p = align_mod._resize_prior_fallback(top_prior, w, h)
    return ref_res, in_bounds, metrics, roma_ms, warped_p


def _post_align_top(
    enhance_mod: Any,
    base: np.ndarray,
    top: np.ndarray,
    in_bounds: np.ndarray,
    metrics: dict[str, Any],
    opts: dict[str, Any],
    prior: np.ndarray,
    warped_top_prior: np.ndarray | None,
    *, steps=None,
) -> tuple[np.ndarray, np.ndarray, str, np.ndarray]:
    import cv2

    from ..pipeline.operations import Steps
    steps = steps or Steps()
    top, tone_status = steps.run("align.tone", enhance_mod._apply_top_tone_match, base, top, in_bounds, opts["tone_match"])
    in_bounds, rim_trim_px = steps.run("align.rim", enhance_mod._trim_white_scan_rim,
        cv2.cvtColor(base, cv2.COLOR_RGB2GRAY), cv2.cvtColor(top, cv2.COLOR_RGB2GRAY), in_bounds
    )
    metrics["rim_trim_px"] = rim_trim_px
    metrics["in_bounds_pct"] = round(float(in_bounds.mean()) * 100.0, 2)
    merged_prior = prior
    if warped_top_prior is not None:
        merged_prior = steps.run("align.prior", np.maximum, prior, np.where(in_bounds, warped_top_prior, np.uint8(0)))
    return top, in_bounds, tone_status, merged_prior


class LayoutInferenceService:
    """In-process layout/RoMa service wrapping `manga_remake.layout` without Rust/IPC."""

    def __init__(
        self,
        models_dir: Path | str | None = None,
        *,
        requested_device: str = "auto",
        allow_cpu_fallback: bool = True,
        detector_factory: Callable[[Path], Any] | None = None,
        roma_loader: Callable[[Path], Any] | None = None,
    ) -> None:
        self._models_dir = resolve_models_dir(models_dir)
        self._requested_device = normalize_requested_device(requested_device)
        self._allow_cpu_fallback = bool(allow_cpu_fallback)
        self._koharu_percent = None
        self._detector_factory = detector_factory
        self._roma_loader = roma_loader
        self._detector: Any | None = None
        self._apex_detector: Any | None = None
        self._roma: Any | None = None
        from ..layout.runtime import LayoutRuntimeState

        if self._requested_device == "cpu" and detector_factory is None and roma_loader is None:
            from .cpu_policy import configure_torch_cpu
            configure_torch_cpu()
        self._runtime_state = LayoutRuntimeState()
        self.model_load_sec = 0.0
        self.detector_load_count = 0
        self.roma_load_count = 0
        self._actual_device = "cpu"

    @property
    def keep_both_oom_disabled(self) -> bool:
        return self._runtime_state.keep_both_oom_disabled

    @property
    def requested_device(self) -> str:
        return self._requested_device

    @property
    def allow_cpu_fallback(self) -> bool:
        return self._allow_cpu_fallback

    @property
    def actual_device(self) -> str:
        if self._apex_detector is not None and hasattr(self._apex_detector, "device"):
            return str(self._apex_detector.device)
        if self._detector is not None and hasattr(self._detector, "device"):
            return str(self._detector.device)
        return self._actual_device

    @property
    def models_dir(self) -> Path:
        return self._models_dir

    def _root_for_layout(self) -> Path:
        return self._models_dir.parent if self._models_dir.name == "models" else self._models_dir

    def _resolve_service_device(self, stage: PipelineStage) -> str:
        from ..layout import runtime

        try:
            return str(
                runtime._resolve_device(
                    self._requested_device,
                    allow_cpu_fallback=self._allow_cpu_fallback,
                )
            )
        except RuntimeError as exc:
            raise EngineError(stage, ErrorCode.EXTERNAL_TOOL_FAILED, str(exc)) from exc

    def configure_koharu(self, percent):
        if self._requested_device == "cpu" and self._detector_factory is None:
            if self._koharu_percent != percent:
                self._detector = None
                self._koharu_percent = percent

    def get_detector(self) -> Any:
        if self._detector is not None:
            return self._detector
        if self._apex_detector is not None:
            self._apex_detector = None
            from ..layout import runtime
            if hasattr(runtime, "_release_cuda"):
                runtime._release_cuda()
        load_start = time.perf_counter()
        weights = self._models_dir / "koharu.safetensors"
        if self._detector_factory is not None:
            resolved_dev = self._resolve_service_device(PipelineStage.SEGMENT)
            self._detector = self._detector_factory(weights)
            if resolved_dev == "cpu" and getattr(self._detector, "device", "cpu") != "cpu":
                if hasattr(self._detector, "move_to"):
                    self._detector.move_to("cpu")
                self._detector.device = "cpu"
        else:
            from ..layout import runtime

            try:
                self._detector = runtime.Detector(
                    weights, percent=self._koharu_percent,
                    device=self._requested_device,
                    allow_cpu_fallback=self._allow_cpu_fallback,
                )
            except RuntimeError as exc:
                raise EngineError(
                    PipelineStage.SEGMENT, ErrorCode.EXTERNAL_TOOL_FAILED, str(exc)
                ) from exc
        self.model_load_sec += time.perf_counter() - load_start
        self.detector_load_count += 1
        self._actual_device = str(getattr(self._detector, "device", "cpu"))
        return self._detector

    def get_apex_detector(self) -> Any:
        if self._apex_detector is not None:
            return self._apex_detector
        if self._detector is not None:
            self._detector = None
            from ..layout import runtime
            if hasattr(runtime, "_release_cuda"):
                runtime._release_cuda()
        load_start = time.perf_counter()
        from ..layout.apex_mask import resolve_apex_weights
        weights = resolve_apex_weights(self._models_dir)
        from ..layout import apex_runtime
        try:
            self._apex_detector = apex_runtime.ApexDetector(
                weights,
                device=self._requested_device,
                allow_cpu_fallback=self._allow_cpu_fallback,
            )
        except FileNotFoundError as exc:
            raise EngineError(
                PipelineStage.SEGMENT, ErrorCode.MISSING_MODEL, f"缺少 apexD1 权重文件: {weights}"
            ) from exc
        except (ValueError, RuntimeError) as exc:
            raise EngineError(
                PipelineStage.SEGMENT, ErrorCode.EXTERNAL_TOOL_FAILED, str(exc)
            ) from exc
        self.model_load_sec += time.perf_counter() - load_start
        self.detector_load_count += 1
        self._actual_device = str(getattr(self._apex_detector, "device", "cpu"))
        return self._apex_detector

    def get_roma(self) -> Any:
        if self._roma is not None:
            return self._roma
        load_start = time.perf_counter()
        root = self._root_for_layout()
        if self._roma_loader is not None:
            resolved_dev = self._resolve_service_device(PipelineStage.ALIGN)
            self._roma = self._roma_loader(root)
            self._runtime_state.roma_device = resolved_dev
        else:
            from ..layout import runtime

            try:
                self._roma = runtime.create_roma_instance(
                    root,
                    target_device=self._requested_device,
                    allow_cpu_fallback=self._allow_cpu_fallback,
                )
            except RuntimeError as exc:
                raise EngineError(
                    PipelineStage.ALIGN, ErrorCode.EXTERNAL_TOOL_FAILED, str(exc)
                ) from exc
            param = next(self._roma.parameters(), None) if hasattr(self._roma, "parameters") else None
            self._runtime_state.roma_device = (
                param.device.type
                if param is not None
                else self._resolve_service_device(PipelineStage.ALIGN)
            )
        self.model_load_sec += time.perf_counter() - load_start
        self.roma_load_count += 1
        return self._roma

    def unload(self) -> None:
        self._detector = None
        self._apex_detector = None
        self._roma = None
        self._runtime_state.roma_device = "cpu"

    def release_all(self) -> None:
        self.unload()
        from ..layout import runtime

        if hasattr(runtime, "_release_cuda"):
            runtime._release_cuda()

    def detect_layout(
        self,
        image_rgb: np.ndarray,
        target: str,
        coord_space: CoordinateSpace,
        input_fingerprint: str,
        cancel_token: CancelToken | None = None,
    ) -> LayoutEvidence:
        """Run RF-DETR layout detection and return `LayoutEvidence` preserving 4-class order."""
        if cancel_token is not None:
            cancel_token.check_cancelled(PipelineStage.SEGMENT)
        detector = self.get_detector()
        groups = detector.detect(np.ascontiguousarray(image_rgb))
        if cancel_token is not None:
            cancel_token.check_cancelled(PipelineStage.SEGMENT)
        h, w = int(image_rgb.shape[0]), int(image_rgb.shape[1])
        return _groups_to_layout_evidence(groups, (h, w), target, coord_space, input_fingerprint)

    def predict_roma_correspondence(
        self,
        base_rgb: np.ndarray,
        top_rgb: np.ndarray,
        cancel_token: CancelToken | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run RoMa correspondence and strictly validate `(H, W, 2)` warp & `(H, W)` confidence."""
        if cancel_token is not None:
            cancel_token.check_cancelled(PipelineStage.ALIGN)
        from ..layout import align

        dev = self._resolve_service_device(PipelineStage.ALIGN)
        _, pred = align._invoke_roma_on_device(
            None,
            base_rgb,
            top_rgb,
            self._root_for_layout(),
            dev,
            roma_loader=lambda _root: self.get_roma(),
            runtime_state=self._runtime_state,
        )
        warp = pred["warp_AB"].float().cpu().numpy().squeeze()
        confidence = pred["overlap_AB"].float().cpu().numpy().squeeze()
        del pred
        _validate_roma_outputs(warp, confidence)
        self._actual_device = str(dev)
        if cancel_token is not None:
            cancel_token.check_cancelled(PipelineStage.ALIGN)
        return warp, confidence

    def prepare_alignment(self, base, top_in, raw, opts, prior_copy, top_prior_copy, run_roma, cancel_token):
        from ..pipeline.operations import Steps
        return self.prepare_components(base, top_in, raw, opts, prior_copy, top_prior_copy,
                                       run_roma, cancel_token, steps=Steps(token=cancel_token))

    def prepare_components(self, base, top_in, raw, opts, prior_copy, top_prior_copy,
                           run_roma, cancel_token, *, steps, detector=None):
        """Sample native RGB and prior together before tone and rim correction."""
        from ..layout import align, enhance

        detector = self.get_detector() if detector is None else detector
        h, w = base.shape[:2]
        aligned, in_bounds, metrics, roma_ms, warped_top_prior = steps.run("align.warp", _align_page_top,
            align, opts, base, top_in, raw, self._root_for_layout(),
            detector, run_roma, w, h, top_prior_copy,
            device_override=self._requested_device,
            allow_cpu_fallback=self._allow_cpu_fallback,
            roma_loader=lambda _root: self.get_roma(),
            runtime_state=self._runtime_state,
        )
        if cancel_token is not None:
            cancel_token.check_cancelled(PipelineStage.ALIGN)
        aligned, in_bounds, tone_status, merged_prior = _post_align_top(
            enhance, base, aligned, in_bounds, metrics, opts, prior_copy, warped_top_prior, steps=steps
        )
        return aligned, in_bounds, metrics, roma_ms, tone_status, merged_prior

    def run_layout_page(
        self,
        base_rgb: np.ndarray,
        top_rgb: np.ndarray,
        prior: np.ndarray,
        *,
        top_prior: np.ndarray | None = None,
        flags: int = 0,
        options_bytes: bytes | None = None,
        cancel_token: CancelToken | None = None,
    ) -> LayoutPageResult:
        """Execute one page through `manga_remake.layout` matching `koharu_layout.py` semantics."""
        t_page = time.perf_counter()
        if cancel_token is not None:
            cancel_token.check_cancelled(PipelineStage.SEGMENT)
        from ..layout import enhance, mask as mask_mod, protocol, runtime

        base = np.ascontiguousarray(base_rgb)
        top_in = np.ascontiguousarray(top_rgb)
        prior_copy = np.ascontiguousarray(prior).copy()
        top_prior_copy = np.ascontiguousarray(top_prior).copy() if top_prior is not None else None
        h, w = int(base.shape[0]), int(base.shape[1])
        opts = (
            protocol._parse_align_options(options_bytes)
            if options_bytes is not None
            else dict(protocol._DEFAULT_ALIGN_OPTS)
        )
        run_roma = bool(flags & protocol.FLAG_ROMA)
        align_only = bool(flags & protocol.FLAG_ALIGN_ONLY)
        detector = self.get_detector()
        raw: list[Any] = []
        raw_ms = top_ms = compose_ms = 0
        if not align_only or run_roma:
            t0 = time.perf_counter()
            raw = detector.detect(base)
            raw_ms = round((time.perf_counter() - t0) * 1000)
        if cancel_token is not None:
            cancel_token.check_cancelled(PipelineStage.SEGMENT)
        aligned, in_bounds, metrics, roma_ms, tone_status, merged_prior = self.prepare_alignment(
            base, top_in, raw, opts, prior_copy, top_prior_copy, run_roma, cancel_token
        )
        raw_objs = sum(len(g) for g in raw)
        if align_only:
            out_mask = np.zeros((h, w), dtype=np.uint8)
            out_text = np.zeros((h, w), dtype=np.uint8)
            top_objs = 0
            c_stats = {"recovered_ink_px": 0, "oob_plain_px": 0}
        else:
            t2 = time.perf_counter()
            translated = detector.detect(aligned)
            top_ms = round((time.perf_counter() - t2) * 1000)
            if cancel_token is not None:
                cancel_token.check_cancelled(PipelineStage.SEGMENT)
            t3 = time.perf_counter()
            out_mask, out_text, c_stats = mask_mod.compose_result(
                base, aligned, raw, translated, merged_prior, valid_bounds=in_bounds,
                mask_expand=opts["mask_expand"], mask_coverage=opts["mask_coverage"],
            )
            compose_ms = round((time.perf_counter() - t3) * 1000)
            top_objs = sum(len(g) for g in translated)
        filtered = enhance._apply_top_denoise(aligned, opts["denoise_level"])
        final_top = enhance._clean_oob_pixels(
            base, enhance._apply_top_sharpen(filtered, opts["sharpen_level"]), in_bounds, out_mask
        )
        runtime._trim_cuda_cache(detector)
        elapsed_ms = round((time.perf_counter() - t_page) * 1000)
        actual_dev = (
            "cpu"
            if self._requested_device == "cpu"
            else str(getattr(detector, "device", "cpu"))
        )
        if runtime._resolve_device(self._requested_device, allow_cpu_fallback=self._allow_cpu_fallback) == "cpu":
            actual_dev = "cpu"
        self._actual_device = actual_dev
        log_metrics: dict[str, Any] = {
            **metrics,
            **c_stats,
            "tone_status": tone_status,
            "raw_ms": raw_ms,
            "roma_ms": roma_ms,
            "top_ms": top_ms,
            "compose_ms": compose_ms,
            "total_ms": elapsed_ms,
            "mask_px": int(np.count_nonzero(out_mask >= 128)),
        }
        emit_inference_log(
            "info",
            "layout_page_done",
            w=w,
            h=h,
            raw_objs=raw_objs,
            top_objs=top_objs,
            route=metrics.get("mode", "unknown"),
            device=actual_dev,
            elapsed_ms=elapsed_ms,
        )
        return LayoutPageResult(
            top=np.ascontiguousarray(final_top),
            mask=np.ascontiguousarray(out_mask),
            text=np.ascontiguousarray(out_text),
            gpu_flag=int(actual_dev in ("cuda", "mps")),
            raw_objs=raw_objs,
            top_objs=top_objs,
            route=str(metrics.get("mode", "unknown")),
            actual_device=actual_dev,
            elapsed_ms=elapsed_ms,
            log_metrics=log_metrics,
        )
