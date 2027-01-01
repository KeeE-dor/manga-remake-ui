"""模型完整性校验、设备选型、显存水位策略及 RF-DETR / RoMa 运行时封装。

位于 `scripts/layout` 运行时层（依赖 `protocol` 与 `geometry`），被 `align`（调用全局单例
`load_roma` 及显存卸载辅助函数）和入口 `scripts/koharu_layout.py`（持有 `Detector` 实例）使用。
"""

import contextlib
import hashlib
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from rfdetr.config import RFDETRSeg2XLargeConfig
from rfdetr.models.lwdetr import build_model_from_config
from safetensors.torch import load_file

from .geometry import _postprocess_kept_masks
from .protocol import SIDE, _log

_DEFAULT_MODEL_SPECS = {
    'koharu.safetensors': (
        186458372,
        '03de2f77281974f5084cdd8652ace2b55dc15ac0378aed66654e62537cdda255',
    ),
    'roma.pt': (
        1095883548,
        '1557dec0d21b62366465f7ff4d5fdf228cc695d0582e196ad2b80e05230828b7',
    ),
}


def _load_model_spec(name):
    """优先从 `scripts/models_manifest.json` 读取模型预期大小与 SHA-256，缺失时回退内置默认值。"""
    default_size, default_sha = _DEFAULT_MODEL_SPECS[name]
    override = os.environ.get('MANGA_MODELS_MANIFEST', '').strip()
    manifest_path = Path(override) if override else Path(__file__).resolve().parents[1] / 'inference' / 'models_manifest.json'
    try:
        data = json.loads(manifest_path.read_text(encoding='utf-8'))
        entry = data.get('models', {}).get(name, {})
        return int(entry['size']), str(entry['sha256']).strip().lower()
    except Exception:
        return default_size, default_sha


WEIGHT_SIZE, WEIGHT_SHA = _load_model_spec('koharu.safetensors')
ROMA_WEIGHT_SIZE, ROMA_WEIGHT_SHA = _load_model_spec('roma.pt')
# loaded from models_manifest.json with built-in fallback


def verify_file_integrity(path, expected_size, expected_sha256):
    """加载权重前先比对字节大小再分块计算 SHA-256，拦截损坏或不完整下载。"""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"{p.name} 缺失或不存在: {p}")
    actual_size = p.stat().st_size
    if actual_size != expected_size:
        raise ValueError(f"{p.name} 文件大小不符（实际 {actual_size} 字节，预期 {expected_size} 字节）")
    digest = hashlib.sha256()
    with p.open('rb') as f:
        for buf in iter(lambda: f.read(1048576), b''):
            digest.update(buf)
    actual_hex = digest.hexdigest().lower()
    expected_hex = expected_sha256.strip().lower()
    if actual_hex != expected_hex:
        raise ValueError(f"{p.name} SHA-256 校验失败（文件可能已损坏）")


def _resolve_model_path(root, env_key, filename):
    env_val = os.environ.get(env_key, '').strip()
    if env_val:
        return Path(env_val)
    models_dir = os.environ.get('MANGA_MODELS_DIR', '').strip()
    if models_dir:
        return Path(models_dir) / filename
    return root / 'models' / filename


def _mps_available():
    return hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()


def _resolve_device(requested_device=None, *, allow_cpu_fallback=True):
    """推理设备选型优先级：强制 CPU 环境变量 > CUDA > MPS > CPU。"""
    if os.environ.get('MANGA_LAYOUT_FORCE_CPU') == '1':
        return 'cpu'
    req = (requested_device or 'auto').strip().lower()
    if req == 'cuda':
        if torch.cuda.is_available():
            return 'cuda'
        if not allow_cpu_fallback:
            raise RuntimeError('requested cuda device unavailable and cpu fallback is disabled')
        return 'cpu'
    if req == 'mps':
        if _mps_available():
            return 'mps'
        if not allow_cpu_fallback:
            raise RuntimeError('requested mps device unavailable and cpu fallback is disabled')
        return 'cpu'
    if req == 'cpu':
        return 'cpu'
    if torch.cuda.is_available():
        return 'cuda'
    if _mps_available():
        return 'mps'
    return 'cpu'


def _release_cuda():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif hasattr(torch, 'mps') and _mps_available():
        torch.mps.empty_cache()


def _cuda_vram_mb():
    if not torch.cuda.is_available():
        return None, None
    try:
        free_b, total_b = torch.cuda.mem_get_info()
        return round(free_b / (1024 * 1024)), round(total_b / (1024 * 1024))
    except Exception:
        return None, None


def _trim_cuda_cache(detector):
    if detector.device == 'cuda' and torch.cuda.is_available():
        try:
            if int(torch.cuda.memory_reserved()) - int(torch.cuda.memory_allocated()) > 1024 ** 3:
                torch.cuda.empty_cache()
        except Exception:
            pass
    else:
        _release_cuda()


# 一旦双模型常驻 CUDA 发生 OOM，进程内永久降级为串行卸载模式，避免后续每页反复 OOM 重试
@dataclass
class LayoutRuntimeState:
    """Per-instance layout/RoMa runtime state for isolated service execution."""

    keep_both_oom_disabled: bool = False
    roma_device: str = 'cpu'


_KEEP_BOTH_OOM_DISABLED = False
# 未显式指定 MANGA_LAYOUT_KEEP_BOTH_ON_CUDA 时，仅当可用显存（含缓存）不低于该水位（GB）才双模型常驻
_DEFAULT_KEEP_BOTH_MIN_FREE_GB = 4.0


def _parse_min_free_gb():
    raw_min_gb = os.environ.get('MANGA_LAYOUT_KEEP_BOTH_MIN_FREE_GB')
    if raw_min_gb is None or not raw_min_gb.strip():
        return _DEFAULT_KEEP_BOTH_MIN_FREE_GB
    try:
        parsed = float(raw_min_gb.strip())
        if parsed >= 0.0 and parsed == parsed and parsed != float('inf'):
            return parsed
    except ValueError:
        pass
    return _DEFAULT_KEEP_BOTH_MIN_FREE_GB


def _should_keep_both_on_cuda(state=None):
    """决定是否让 RF-DETR 与 RoMa 同时驻留 CUDA，降低单卡低显存 OOM 风险。"""
    oom_disabled = state.keep_both_oom_disabled if state is not None else _KEEP_BOTH_OOM_DISABLED
    if oom_disabled or os.environ.get('MANGA_LAYOUT_FORCE_CPU') == '1':
        return False
    raw = os.environ.get('MANGA_LAYOUT_KEEP_BOTH_ON_CUDA')
    if raw is not None:
        val = raw.strip().lower()
        if val in ('0', 'false', 'no', 'off'):
            return False
        if val in ('1', 'true', 'yes', 'on'):
            return bool(torch.cuda.is_available())
    if not torch.cuda.is_available():
        return False
    min_free_gb = _parse_min_free_gb()
    try:
        free_bytes, _total_bytes = torch.cuda.mem_get_info()
        try:
            # 计入 PyTorch 分配器已保留但未分配的空闲缓存，避免高估显存紧张程度
            cached_free = max(0, int(torch.cuda.memory_reserved()) - int(torch.cuda.memory_allocated()))
            free_bytes += cached_free
        except Exception:
            pass
        return free_bytes >= min_free_gb * (1024 ** 3)
    except Exception:
        return False


def _load_koharu_weights(net, weights):
    """严格校对 koharu 权重键；仅允许缺失新版 rfdetr 新增的 `_kp_active_mask` 缓冲。"""
    missing, unexpected = net.load_state_dict(load_file(str(weights)), strict=False)
    allowed_missing = {k for k in missing if k == '_kp_active_mask' or k.endswith('._kp_active_mask')}
    blocking = [k for k in missing if k not in allowed_missing]
    if blocking or unexpected:
        raise RuntimeError(f'incompatible koharu weights: missing={blocking[:5]} unexpected={list(unexpected)[:5]}')


def _canvas_size(w, h, percent):
    longest = max(w, h)
    target = SIDE if percent is None else min(SIDE, max(1, (longest * percent + 50) // 100))
    # Pad to the backbone grid. Padding never enlarges the page itself.
    side = max(384, ((target + 47) // 48) * 48)
    scale = target / longest
    return max(1, round(w * scale)), max(1, round(h * scale)), side


class Detector:
    """RF-DETR 分割检测器封装，支持按需在 GPU/CPU 间迁移以配合 RoMa 共享显存。"""
    percent = None

    def __init__(self, weights, *, device=None, allow_cpu_fallback=True, percent=None):
        t0 = time.perf_counter()
        verify_file_integrity(weights, WEIGHT_SIZE, WEIGHT_SHA)

        self._allow_cpu_fallback = bool(allow_cpu_fallback)
        self.device = _resolve_device(device, allow_cpu_fallback=self._allow_cpu_fallback)
        self._on_device = self.device
        if self.device == "cpu":
            self.percent = percent
        cfg = RFDETRSeg2XLargeConfig(
            resolution=SIDE, positional_encoding_size=160, num_classes=4, pretrain_weights=None
        )
        self.net = build_model_from_config(cfg)
        _load_koharu_weights(self.net, weights)
        self.net.eval().to(self.device)
        _log(
            'info',
            'detector_loaded',
            device=self.device,
            elapsed_ms=round((time.perf_counter() - t0) * 1000),
            weights=str(weights), percent=self.percent,
        )

    def move_to(self, target):
        """仅在目标设备变化时搬运权重；回退 CPU 时立即清空 GPU 缓存以腾出显存给 RoMa。"""
        if self._on_device != target:
            self.net.to(target)
            self._on_device = target
            if target == 'cpu':
                _release_cuda()

    def _prepare_canvas(self, rgb):
        h, w = rgb.shape[:2]
        rw, rh, side = _canvas_size(w, h, self.percent)
        canvas = np.full((side, side, 3), 255, np.uint8)
        canvas[:rh, :rw] = cv2.resize(rgb, (rw, rh), interpolation=cv2.INTER_AREA if max(rw, rh) < max(w, h) else cv2.INTER_LINEAR)
        return canvas, h, w

    def _extract_kept_masks(self, pred_logits, pred_masks):
        scores, labels = pred_logits.float().sigmoid().max(-1)
        if not torch.isfinite(scores).all() or not torch.isfinite(pred_masks).all():
            raise ValueError("nonfinite prediction")
        scores_cpu = scores.cpu().tolist()
        labels_cpu = labels.cpu().tolist()
        order = scores.argsort(descending=True).cpu().tolist()
        keep_indices = [i for i in order if labels_cpu[i] < 4 and scores_cpu[i] >= (.35, .4, .4, .5)[labels_cpu[i]]]
        return [(labels_cpu[i], pred_masks[i].float().squeeze().cpu().numpy()) for i in keep_indices]

    @torch.inference_mode()
    def detect(self, rgb):
        self.move_to(self.device)
        canvas, h, w = self._prepare_canvas(rgb)
        x = torch.from_numpy(canvas).to(self.device).float() / 255
        x = ((x - x.new_tensor([.485, .456, .406])) / x.new_tensor([.229, .224, .225])).permute(2, 0, 1).unsqueeze(0)
        try:
            with (torch.autocast('cuda', dtype=torch.bfloat16, enabled=torch.cuda.is_bf16_supported()) if self.device == 'cuda' else contextlib.nullcontext()):
                out = self.net(x)
        except (RuntimeError, TypeError, NotImplementedError) as _exc:
            if self.device != 'mps' or not self._allow_cpu_fallback:
                raise
            _log('warn', 'detector_mps_fallback_cpu', reason=str(_exc)[:200])
            self.device = 'cpu'
            self.move_to('cpu')
            x = x.to('cpu')
            out = self.net(x)
        del x
        try:
            kept_masks = self._extract_kept_masks(out['pred_logits'][0], out['pred_masks'][0])
        finally:
            del out
        if self.percent is None:
            return _postprocess_kept_masks(kept_masks, h, w)
        rw, rh, side = _canvas_size(w, h, self.percent)
        return _postprocess_kept_masks(kept_masks, h, w, max(rw, rh) / side)


# 进程级 RoMa 单例与其当前所在设备，避免每页重复从磁盘加载约 1.1 GB 权重
_ROMA = None
_ROMA_DEVICE = 'cpu'


from functools import wraps
from threading import RLock

_roma_lock = RLock()


def serialized_roma(fn):
    """RoMa allocates tensors on a module-wide device, even for separate models."""
    @wraps(fn)
    def call(*args, **kwargs):
        with _roma_lock:
            return fn(*args, **kwargs)
    return call


def _set_roma_device(target_device):
    """同步 romav2 子模块中的全局 `device` 引用，确保设备迁移后张量分配位置一致。"""
    dev = torch.device(target_device)
    for name, mod in list(sys.modules.items()):
        if (name == 'romav2' or name.startswith('romav2.')) and isinstance(getattr(mod, 'device', None), torch.device):
            mod.device = dev


@serialized_roma
def create_roma_instance(root, *, target_device=None, allow_cpu_fallback=True):
    """懒加载全局单例 RoMaV2；劫持 torch.hub 以完全离线地从本地仓库加载 DINOv3 与权重。"""
    global _ROMA, _ROMA_DEVICE
    if True:
        t0 = time.perf_counter()
        from unittest.mock import patch
        vision_override = os.environ.get('MANGA_VISION_DIR', '').strip()
        lib = Path(vision_override) if vision_override else Path(__file__).resolve().parents[1] / 'vendor_vision'
        sys.path.insert(0, str(lib / 'roma/src'))
        from romav2 import RoMaV2
        resolved_dev = _resolve_device(target_device, allow_cpu_fallback=allow_cpu_fallback)
        _set_roma_device(resolved_dev)
        path = _resolve_model_path(root, 'MANGA_ROMA_WEIGHTS', 'roma.pt')
        verify_file_integrity(path, ROMA_WEIGHT_SIZE, ROMA_WEIGHT_SHA)
        hub_load = torch.hub.load

        def local_backbone(*args, **kw):
            return hub_load(str(lib / 'dino'), 'dinov3_vitl16', source='local', pretrained=False)

        with patch.object(torch.hub, 'load', local_backbone), patch.object(
            torch.hub, 'load_state_dict_from_url', lambda *a, **kw: torch.load(path, map_location='cpu', weights_only=True)
        ):
            roma_model = RoMaV2(RoMaV2.Cfg(setting="base")).eval()
        param = next(roma_model.parameters(), None)
        actual_dev = param.device.type if param is not None else resolved_dev
        free_mb, total_mb = _cuda_vram_mb()
        _log(
            'info',
            'roma_loaded',
            device=actual_dev,
            elapsed_ms=round((time.perf_counter() - t0) * 1000),
            vram_free_mb=free_mb,
            vram_total_mb=total_mb,
        )
    return roma_model


def load_roma(root):
    """懒加载全局单例 RoMaV2；复用 create_roma_instance 保持与服务隔离实例一致。"""
    global _ROMA, _ROMA_DEVICE
    if _ROMA is None:
        _ROMA = create_roma_instance(root)
        param = next(_ROMA.parameters(), None)
        _ROMA_DEVICE = param.device.type if param is not None else _resolve_device()
    return _ROMA
