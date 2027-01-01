import contextlib
import importlib.util
import io
import os
import struct
import sys
import types
import unittest
import warnings
from pathlib import Path
from unittest import mock

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))


def _ensure_stub_deps():
    """Install lightweight stubs only for heavy optional deps absent from this Python."""
    if importlib.util.find_spec('cv2') is None and 'cv2' not in sys.modules:
        cv2_mod = types.ModuleType('cv2')
        cv2_mod.COLOR_RGB2GRAY = 0
        cv2_mod.INTER_NEAREST = 0
        cv2_mod.INTER_LINEAR = 1
        cv2_mod.INTER_CUBIC = 2
        cv2_mod.INTER_AREA = 3
        cv2_mod.BORDER_REPLICATE = 1
        cv2_mod.cvtColor = lambda img, _code: img[:, :, 0] if img.ndim == 3 else img
        cv2_mod.resize = lambda img, size, **_kw: img[:size[1], :size[0]]
        sys.modules['cv2'] = cv2_mod

    if importlib.util.find_spec('torch') is None and 'torch' not in sys.modules:
        torch_mod = types.ModuleType('torch')

        class _CudaOutOfMemoryError(RuntimeError):
            pass

        cuda_mod = types.ModuleType('torch.cuda')
        cuda_mod.OutOfMemoryError = _CudaOutOfMemoryError
        cuda_mod.is_available = lambda: False
        cuda_mod.is_bf16_supported = lambda: False
        cuda_mod.empty_cache = lambda: None
        cuda_mod.mem_get_info = lambda: (0, 0)

        backends_mod = types.ModuleType('torch.backends')
        mps_backend = types.ModuleType('torch.backends.mps')
        mps_backend.is_available = lambda: False
        backends_mod.mps = mps_backend

        nn_mod = types.ModuleType('torch.nn')
        nn_f_mod = types.ModuleType('torch.nn.functional')
        nn_mod.functional = nn_f_mod

        def _inference_mode(fn=None):
            if fn is None:
                return lambda f: f
            return fn

        class _FakeDevice:
            def __init__(self, spec):
                self.type = str(spec).split(':', 1)[0]

            def __eq__(self, other):
                return isinstance(other, _FakeDevice) and self.type == other.type

        torch_mod.device = _FakeDevice
        torch_mod.cuda = cuda_mod
        torch_mod.backends = backends_mod
        torch_mod.nn = nn_mod
        torch_mod.bfloat16 = 'bfloat16'
        torch_mod.inference_mode = _inference_mode
        torch_mod.set_float32_matmul_precision = lambda _p: None
        torch_mod.autocast = lambda *_a, **_kw: contextlib.nullcontext()

        sys.modules['torch'] = torch_mod
        sys.modules['torch.cuda'] = cuda_mod
        sys.modules['torch.backends'] = backends_mod
        sys.modules['torch.backends.mps'] = mps_backend
        sys.modules['torch.nn'] = nn_mod
        sys.modules['torch.nn.functional'] = nn_f_mod

    if importlib.util.find_spec('safetensors') is None and 'safetensors' not in sys.modules:
        st_mod = types.ModuleType('safetensors')
        st_torch = types.ModuleType('safetensors.torch')
        st_torch.load_file = lambda _p: {}
        st_mod.torch = st_torch
        sys.modules['safetensors'] = st_mod
        sys.modules['safetensors.torch'] = st_torch

    if importlib.util.find_spec('rfdetr') is None and 'rfdetr' not in sys.modules:
        rf_mod = types.ModuleType('rfdetr')
        rf_cfg = types.ModuleType('rfdetr.config')
        rf_models = types.ModuleType('rfdetr.models')
        rf_lwdetr = types.ModuleType('rfdetr.models.lwdetr')
        rf_cfg.RFDETRSeg2XLargeConfig = lambda **_kw: object()
        rf_lwdetr.build_model_from_config = lambda _cfg: object()
        sys.modules['rfdetr'] = rf_mod
        sys.modules['rfdetr.config'] = rf_cfg
        sys.modules['rfdetr.models'] = rf_models
        sys.modules['rfdetr.models.lwdetr'] = rf_lwdetr


_ensure_stub_deps()

import numpy as np  # noqa: E402
import koharu_layout as kl  # noqa: E402
from layout import align as align_mod, runtime as runtime_mod  # noqa: E402

GIB = 1024 ** 3


class _FakeTensor:
    def __init__(self, arr):
        self._arr = np.asarray(arr, dtype=np.float32)

    def float(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self._arr


class _FakeDetector:
    def __init__(self, device='cuda'):
        self.device = device
        self.moves = []

    def move_to(self, target):
        self.moves.append(target)

    def detect(self, _rgb):
        return [[], [], [], []]


class _FakeRoMa:
    def __init__(self, fail_first_oom=False):
        self.devices = []
        self.match_calls = 0
        self._fail_first_oom = fail_first_oom

    def to(self, target):
        self.devices.append(target)
        return self

    def match(self, base, _top):
        self.match_calls += 1
        if self._fail_first_oom and self.match_calls == 1:
            raise kl.torch.cuda.OutOfMemoryError('CUDA out of memory')
        h, w = base.shape[:2]
        return {
            'warp_AB': _FakeTensor(np.zeros((1, h, w, 2), dtype=np.float32)),
            'overlap_AB': _FakeTensor(np.zeros((1, h, w), dtype=np.float32)),
        }


class KeepBothOnCudaPolicyTests(unittest.TestCase):
    def setUp(self):
        self._orig_oom_disabled = runtime_mod._KEEP_BOTH_OOM_DISABLED
        self._orig_roma_device = runtime_mod._ROMA_DEVICE
        runtime_mod._KEEP_BOTH_OOM_DISABLED = False
        runtime_mod._ROMA_DEVICE = 'cpu'
        self._env_patch = mock.patch.dict(os.environ, {}, clear=False)
        self._env_patch.start()
        for key in (
            'MANGA_LAYOUT_KEEP_BOTH_ON_CUDA',
            'MANGA_LAYOUT_KEEP_BOTH_MIN_FREE_GB',
            'MANGA_LAYOUT_FORCE_CPU',
        ):
            os.environ.pop(key, None)

    def tearDown(self):
        self._env_patch.stop()
        runtime_mod._KEEP_BOTH_OOM_DISABLED = self._orig_oom_disabled
        runtime_mod._ROMA_DEVICE = self._orig_roma_device

    def test_legacy_keep_both_global_removed(self):
        self.assertFalse(hasattr(kl, '_KEEP_BOTH_ON_CUDA'))

    def test_env_truthy_values_enable_when_cuda_available(self):
        for val in ('1', 'true', 'TRUE', 'Yes', 'on', '  On  '):
            os.environ['MANGA_LAYOUT_KEEP_BOTH_ON_CUDA'] = val
            with mock.patch.object(kl.torch.cuda, 'is_available', return_value=True), \
                 mock.patch.object(kl.torch.cuda, 'mem_get_info', side_effect=AssertionError('should not query VRAM')):
                self.assertTrue(kl._should_keep_both_on_cuda(), f'expected True for {val!r}')

    def test_env_truthy_respects_cuda_unavailable_and_force_cpu(self):
        os.environ['MANGA_LAYOUT_KEEP_BOTH_ON_CUDA'] = '1'
        with mock.patch.object(kl.torch.cuda, 'is_available', return_value=False):
            self.assertFalse(kl._should_keep_both_on_cuda())

        os.environ['MANGA_LAYOUT_FORCE_CPU'] = '1'
        with mock.patch.object(kl.torch.cuda, 'is_available', return_value=True):
            self.assertFalse(kl._should_keep_both_on_cuda())

    def test_env_falsy_values_always_disable(self):
        for val in ('0', 'false', 'FALSE', 'No', 'off', '  Off '):
            os.environ['MANGA_LAYOUT_KEEP_BOTH_ON_CUDA'] = val
            with mock.patch.object(kl.torch.cuda, 'is_available', return_value=True), \
                 mock.patch.object(kl.torch.cuda, 'mem_get_info', return_value=(24 * GIB, 24 * GIB)):
                self.assertFalse(kl._should_keep_both_on_cuda(), f'expected False for {val!r}')

    def test_oom_disabled_flag_overrides_env_and_vram(self):
        runtime_mod._KEEP_BOTH_OOM_DISABLED = True
        os.environ['MANGA_LAYOUT_KEEP_BOTH_ON_CUDA'] = '1'
        with mock.patch.object(kl.torch.cuda, 'is_available', return_value=True), \
             mock.patch.object(kl.torch.cuda, 'mem_get_info', return_value=(24 * GIB, 24 * GIB)):
            self.assertFalse(kl._should_keep_both_on_cuda())

        os.environ.pop('MANGA_LAYOUT_KEEP_BOTH_ON_CUDA', None)
        with mock.patch.object(kl.torch.cuda, 'is_available', return_value=True), \
             mock.patch.object(kl.torch.cuda, 'mem_get_info', return_value=(24 * GIB, 24 * GIB)):
            self.assertFalse(kl._should_keep_both_on_cuda())

    def test_vram_threshold_default_and_override(self):
        with mock.patch.object(kl.torch.cuda, 'is_available', return_value=True):
            with mock.patch.object(kl.torch.cuda, 'mem_get_info', return_value=(4 * GIB, 16 * GIB)):
                self.assertTrue(kl._should_keep_both_on_cuda())
            with mock.patch.object(kl.torch.cuda, 'mem_get_info', return_value=(4 * GIB - 1, 16 * GIB)):
                self.assertFalse(kl._should_keep_both_on_cuda())

            os.environ['MANGA_LAYOUT_KEEP_BOTH_MIN_FREE_GB'] = '6.5'
            with mock.patch.object(kl.torch.cuda, 'mem_get_info', return_value=(int(6.5 * GIB), 12 * GIB)):
                self.assertTrue(kl._should_keep_both_on_cuda())
            with mock.patch.object(kl.torch.cuda, 'mem_get_info', return_value=(6 * GIB, 12 * GIB)):
                self.assertFalse(kl._should_keep_both_on_cuda())

            os.environ['MANGA_LAYOUT_KEEP_BOTH_MIN_FREE_GB'] = 'invalid'
            with mock.patch.object(kl.torch.cuda, 'mem_get_info', return_value=(3 * GIB, 12 * GIB)):
                self.assertFalse(kl._should_keep_both_on_cuda())

    def test_vram_query_exception_falls_back_false(self):
        with mock.patch.object(kl.torch.cuda, 'is_available', return_value=True), \
             mock.patch.object(kl.torch.cuda, 'mem_get_info', side_effect=RuntimeError('cuda driver error')):
            self.assertFalse(kl._should_keep_both_on_cuda())

    def test_refine_cuda_oom_triggers_downgrade_and_retry(self):
        os.environ['MANGA_LAYOUT_KEEP_BOTH_ON_CUDA'] = '1'
        detector = _FakeDetector(device='cuda')
        roma = _FakeRoMa(fail_first_oom=True)
        base = np.zeros((4, 4, 3), dtype=np.uint8)
        top = np.zeros((4, 4, 3), dtype=np.uint8)
        raw = [[], [], [], []]

        with mock.patch.object(runtime_mod, 'load_roma', return_value=roma), \
             mock.patch.object(runtime_mod, '_resolve_device', return_value='cuda'), \
             mock.patch.object(runtime_mod, '_release_cuda') as release_mock, \
             mock.patch.object(kl.torch.cuda, 'is_available', return_value=True), \
             mock.patch.object(kl.torch.cuda, 'is_bf16_supported', return_value=False), \
             mock.patch.object(kl.torch, 'set_float32_matmul_precision'), \
             mock.patch.object(kl.torch, 'autocast', return_value=contextlib.nullcontext()):
            out = kl.refine(base, top, raw, Path('.'), detector=detector)

        self.assertEqual(out.shape, top.shape)
        self.assertTrue(runtime_mod._KEEP_BOTH_OOM_DISABLED)
        self.assertEqual(roma.match_calls, 2)
        self.assertEqual(detector.moves, ['cpu'])
        self.assertEqual(runtime_mod._ROMA_DEVICE, 'cpu')
        self.assertGreaterEqual(release_mock.call_count, 2)
        with mock.patch.object(kl.torch.cuda, 'is_available', return_value=True):
            self.assertFalse(kl._should_keep_both_on_cuda())

    def test_refine_load_roma_cuda_oom_triggers_downgrade_and_retry(self):
        os.environ['MANGA_LAYOUT_KEEP_BOTH_ON_CUDA'] = '1'
        detector = _FakeDetector(device='cuda')
        roma = _FakeRoMa(fail_first_oom=False)
        base = np.zeros((4, 4, 3), dtype=np.uint8)
        top = np.zeros((4, 4, 3), dtype=np.uint8)
        raw = [[], [], [], []]

        with mock.patch.object(
            runtime_mod,
            'load_roma',
            side_effect=[kl.torch.cuda.OutOfMemoryError('CUDA out of memory'), roma],
        ) as load_mock, \
             mock.patch.object(runtime_mod, '_resolve_device', return_value='cuda'), \
             mock.patch.object(runtime_mod, '_release_cuda') as release_mock, \
             mock.patch.object(kl.torch.cuda, 'is_available', return_value=True), \
             mock.patch.object(kl.torch.cuda, 'is_bf16_supported', return_value=False), \
             mock.patch.object(kl.torch, 'set_float32_matmul_precision'), \
             mock.patch.object(kl.torch, 'autocast', return_value=contextlib.nullcontext()):
            out = kl.refine(base, top, raw, Path('.'), detector=detector)

        self.assertEqual(out.shape, top.shape)
        self.assertTrue(runtime_mod._KEEP_BOTH_OOM_DISABLED)
        self.assertEqual(load_mock.call_count, 2)
        self.assertEqual(roma.match_calls, 1)
        self.assertEqual(detector.moves, ['cpu'])
        self.assertEqual(runtime_mod._ROMA_DEVICE, 'cpu')
        self.assertGreaterEqual(release_mock.call_count, 2)

    def test_refine_keeps_both_on_cuda_when_no_oom(self):
        os.environ['MANGA_LAYOUT_KEEP_BOTH_ON_CUDA'] = '1'
        detector = _FakeDetector(device='cuda')
        roma = _FakeRoMa(fail_first_oom=False)
        base = np.zeros((4, 4, 3), dtype=np.uint8)
        top = np.zeros((4, 4, 3), dtype=np.uint8)
        raw = [[], [], [], []]

        with mock.patch.object(runtime_mod, 'load_roma', return_value=roma), \
             mock.patch.object(runtime_mod, '_resolve_device', return_value='cuda'), \
             mock.patch.object(runtime_mod, '_release_cuda') as release_mock, \
             mock.patch.object(kl.torch.cuda, 'is_available', return_value=True), \
             mock.patch.object(kl.torch.cuda, 'is_bf16_supported', return_value=False), \
             mock.patch.object(kl.torch, 'set_float32_matmul_precision'), \
             mock.patch.object(kl.torch, 'autocast', return_value=contextlib.nullcontext()):
            kl.refine(base, top, raw, Path('.'), detector=detector)

        self.assertFalse(runtime_mod._KEEP_BOTH_OOM_DISABLED)
        self.assertEqual(detector.moves, [])
        self.assertEqual(runtime_mod._ROMA_DEVICE, 'cuda')
        self.assertEqual(release_mock.call_count, 0)

    def test_serve_end_of_page_unload_respects_keep_both_policy(self):
        def _run_one_page(device, keep_both_env):
            if keep_both_env is None:
                os.environ.pop('MANGA_LAYOUT_KEEP_BOTH_ON_CUDA', None)
            else:
                os.environ['MANGA_LAYOUT_KEEP_BOTH_ON_CUDA'] = keep_both_env
            w, h, flags = 2, 2, 0
            payload = (
                struct.pack('<III', w, h, flags)
                + bytes(w * h * 3)
                + bytes(w * h * 3)
                + bytes(w * h)
            )
            reader = io.BytesIO(payload)
            writer = io.BytesIO()
            detector = _FakeDetector(device=device)
            zero_mask = np.zeros((h, w), dtype=np.uint8)
            with mock.patch.object(kl, 'Detector', return_value=detector), \
                 mock.patch.object(kl, 'compose', return_value=(zero_mask, zero_mask)), \
                 mock.patch.object(kl.torch.cuda, 'is_available', return_value=(device == 'cuda')):
                kl.serve(Path('.'), reader, writer)
            return detector.moves

        self.assertEqual(_run_one_page('cuda', '1'), [])
        self.assertEqual(_run_one_page('cuda', '0'), [])
        self.assertEqual(_run_one_page('mps', '1'), [])

    def test_set_roma_device_syncs_loaded_romav2_modules(self):
        mps_dev = kl.torch.device('mps')
        root_mod = types.ModuleType('romav2')
        root_mod.device = mps_dev
        sub_mod = types.ModuleType('romav2.matcher')
        sub_mod.device = mps_dev
        str_mod = types.ModuleType('romav2.non_device')
        str_mod.device = 'mps'
        other_mod = types.ModuleType('unrelated_pkg')
        other_mod.device = mps_dev

        with mock.patch.dict(sys.modules, {
            'romav2': root_mod,
            'romav2.matcher': sub_mod,
            'romav2.non_device': str_mod,
            'unrelated_pkg': other_mod,
        }):
            kl._set_roma_device('cpu')

        self.assertEqual(root_mod.device, kl.torch.device('cpu'))
        self.assertEqual(sub_mod.device, kl.torch.device('cpu'))
        self.assertEqual(str_mod.device, 'mps')
        self.assertEqual(other_mod.device, mps_dev)

    def test_romav2_device_module_respects_force_cpu(self):
        device_py = _SCRIPTS_DIR / 'vision' / 'roma' / 'src' / 'romav2' / 'device.py'
        spec = importlib.util.spec_from_file_location('_test_romav2_device', device_py)

        def _eval_device(force_cpu, cuda_ok, mps_ok):
            if force_cpu is None:
                os.environ.pop('MANGA_LAYOUT_FORCE_CPU', None)
            else:
                os.environ['MANGA_LAYOUT_FORCE_CPU'] = force_cpu
            mod = importlib.util.module_from_spec(spec)
            with mock.patch.object(kl.torch.cuda, 'is_available', return_value=cuda_ok), \
                 mock.patch.object(kl.torch.backends.mps, 'is_available', return_value=mps_ok):
                spec.loader.exec_module(mod)
            return mod.device

        self.assertEqual(_eval_device('1', True, True), kl.torch.device('cpu'))
        self.assertEqual(_eval_device(None, False, True), kl.torch.device('mps'))

    def test_serve_reports_mps_as_gpu(self):
        w, h, flags = 2, 2, 0
        payload = struct.pack('<III', w, h, flags) + bytes(w * h * 7)
        writer = io.BytesIO()
        detector = _FakeDetector(device='mps')
        zero_mask = np.zeros((h, w), dtype=np.uint8)
        with mock.patch.object(kl, 'Detector', return_value=detector), \
             mock.patch.object(kl, 'compose', return_value=(zero_mask, zero_mask)):
            kl.serve(Path('.'), io.BytesIO(payload), writer)
        magic, gpu_flag, _c0, _c1 = struct.unpack('<4sIII', writer.getvalue()[:16])
        self.assertEqual(magic, b'KHL1')
        self.assertEqual(gpu_flag, 1)

    def test_serve_align_only_skips_top_detect_and_compose(self):
        w, h, flags = 2, 2, 3
        payload = struct.pack('<III', w, h, flags) + bytes(w * h * 7)
        writer = io.BytesIO()
        detector = _FakeDetector(device='cpu')
        detect_inputs = []
        orig_detect = detector.detect

        def _record_detect(rgb):
            detect_inputs.append(rgb)
            return orig_detect(rgb)

        detector.detect = _record_detect
        refined = np.full((h, w, 3), 77, dtype=np.uint8)
        with mock.patch.object(kl, 'Detector', return_value=detector), \
             mock.patch.object(kl, 'refine', return_value=refined) as refine_mock, \
             mock.patch.object(kl, 'compose', side_effect=AssertionError('compose must not run')):
            kl.serve(Path('.'), io.BytesIO(payload), writer)

        self.assertEqual(refine_mock.call_count, 1)
        self.assertEqual(len(detect_inputs), 1)
        data = writer.getvalue()
        magic, gpu_flag, raw_objs, top_objs = struct.unpack('<4sIII', data[:16])
        self.assertEqual(magic, b'KHL1')
        self.assertEqual(gpu_flag, 0)
        self.assertEqual(raw_objs, 0)
        self.assertEqual(top_objs, 0)
        body = data[16:]
        stride = w * h
        out_top = np.frombuffer(body[:stride * 3], dtype=np.uint8).reshape(h, w, 3)
        mask = np.frombuffer(body[stride * 3:stride * 4], dtype=np.uint8).reshape(h, w)
        text = np.frombuffer(body[stride * 4:stride * 5], dtype=np.uint8).reshape(h, w)
        np.testing.assert_array_equal(out_top, refined)
        self.assertEqual(int(mask.sum()), 0)
        self.assertEqual(int(text.sum()), 0)

    def test_structured_log_writes_valid_json_to_stderr_only(self):
        out_buf = io.StringIO()
        err_buf = io.StringIO()
        with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
            kl._log('INFO', 'page_done', w=800, h=1200, roma=True, skipped=None)
        self.assertEqual(out_buf.getvalue(), '')
        line = err_buf.getvalue().strip()
        self.assertTrue(line.startswith('@KHL_LOG '))
        parsed = kl.json.loads(line[len('@KHL_LOG '):])
        self.assertEqual(parsed['level'], 'info')
        self.assertEqual(parsed['event'], 'page_done')
        self.assertEqual(parsed['w'], 800)
        self.assertEqual(parsed['h'], 1200)
        self.assertIs(parsed['roma'], True)
        self.assertNotIn('skipped', parsed)

    def test_refine_sets_highest_matmul_precision_on_cpu_and_mps(self):
        base = np.zeros((16, 16, 3), dtype=np.uint8)
        top = np.zeros((16, 16, 3), dtype=np.uint8)
        raw = [[], [], [], []]

        class _CheckingRoma:
            def to(self, _dev):
                return self

            def match(self, _a, _b):
                return {
                    'warp_AB': kl.torch.zeros((4, 4, 2), dtype=kl.torch.float32),
                    'overlap_AB': kl.torch.zeros((4, 4), dtype=kl.torch.float32),
                }

        for dev in ('cpu', 'mps'):
            prec_mock = mock.MagicMock()
            with mock.patch.object(runtime_mod, '_resolve_device', return_value=dev), \
                 mock.patch.object(runtime_mod, 'load_roma', return_value=_CheckingRoma()), \
                 mock.patch.object(runtime_mod, '_set_roma_device'), \
                 mock.patch.object(runtime_mod, '_release_cuda'), \
                 mock.patch.object(align_mod, '_apply_roma_warp', return_value=top), \
                 mock.patch.object(kl.torch, 'set_float32_matmul_precision', prec_mock):
                kl.refine(base, top, raw, Path('.'), detector=None)
            prec_mock.assert_called_with('highest')


@unittest.skipUnless(hasattr(kl.cv2, 'findContours'), 'requires real OpenCV')
class ComposeGeometryTests(unittest.TestCase):
    def _make_bordered_bubble_pair(self, h=200, w=200):
        base = np.full((h, w, 3), 240, dtype=np.uint8)
        top = np.full((h, w, 3), 240, dtype=np.uint8)
        # Draw a solid dark oval bubble outline shared by both base and top.
        for img in (base, top):
            kl.cv2.ellipse(img, (100, 100), (50, 75), 0, 0, 360, (255, 255, 255), -1)
            kl.cv2.ellipse(img, (100, 100), (50, 75), 0, 0, 360, (20, 20, 20), 4)
        bmask = np.zeros((h, w), dtype=np.uint8)
        kl.cv2.ellipse(bmask, (100, 100), (50, 75), 0, 0, 360, 1, -1)
        return base, top, bmask > 0

    def test_bubble_hole_fill_merge_and_nested_filter(self):
        h, w = 200, 200
        b1 = np.zeros((h, w), dtype=bool)
        b1[30:170, 50:150] = True
        b1[85:115, 90:110] = False  # internal hole (e.g. hollow heart / wavy line)
        b2 = np.zeros((h, w), dtype=bool)
        b2[26:168, 52:152] = True  # slightly shifted top bubble of same balloon
        tiny_heart = np.zeros((h, w), dtype=bool)
        tiny_heart[130:150, 90:110] = True  # nested tiny false bubble (<1/6 area)

        merged = kl._solidify_and_merge_bubbles([b1, tiny_heart], [b2])
        self.assertEqual(len(merged), 1)
        self.assertTrue(merged[0][0][100, 100])  # hole filled

    def test_plain_paper_room_accepts_dense_bold_text_and_rejects_screentone(self):
        h, w = 160, 120
        core = np.zeros((h, w), dtype=bool)
        core[20:140, 20:100] = True
        bbox = kl._mask_bbox(core)
        # White bubble with dense bold black strokes + anti-aliased gray halo (undetected glyphs)
        base_g = np.full((h, w), 255, dtype=np.uint8)
        top_g = np.full((h, w), 255, dtype=np.uint8)
        for y in range(30, 130, 18):
            kl.cv2.line(top_g, (28, y), (92, y), 20, 6, kl.cv2.LINE_AA)
            kl.cv2.line(base_g, (32, y + 4), (88, y + 4), 20, 4, kl.cv2.LINE_AA)
        self.assertTrue(kl._is_plain_paper_room(core, bbox, top_g, base_g))

        # Screentone gray bubble must be rejected
        tone_g = np.full((h, w), 180, dtype=np.uint8)
        tone_g[::2, ::2] = 225
        self.assertFalse(kl._is_plain_paper_room(core, bbox, tone_g, tone_g))

    def test_plain_bubble_expands_to_inner_border_without_eating_outline(self):
        base, top, bmask = self._make_bordered_bubble_pair()
        # Center JP text replaced by CN text, PLUS a JP stroke right next to inner top-left border
        kl.cv2.rectangle(base, (88, 70), (112, 115), (15, 15, 15), -1)
        kl.cv2.rectangle(top, (86, 80), (114, 125), (15, 15, 15), -1)
        kl.cv2.rectangle(base, (58, 92), (64, 108), (15, 15, 15), -1)  # rim-adjacent JP leftover

        glyph = np.zeros((200, 200), dtype=bool)
        glyph[70:115, 88:112] = True
        raw = [[], [glyph], [bmask], []]
        translated = [[], [], [bmask], []]
        prior = np.zeros((200, 200), dtype=np.uint8)

        mask, _text = kl.compose(base, top, raw, translated, prior)
        # Rim-adjacent JP leftover must be covered
        self.assertTrue((mask[92:108, 58:64] == 255).all())
        # Shared outer bubble border on left/right must remain protected (0)
        self.assertEqual(int(mask[100, 50]), 0)
        self.assertEqual(int(mask[100, 150]), 0)

    def test_ctd_prior_activates_bubble_missed_by_rfdetr(self):
        base, top, bmask = self._make_bordered_bubble_pair()
        # Top half changed text detected ONLY by CTD prior; bottom half has leftover JP stroke
        kl.cv2.rectangle(base, (88, 55), (112, 85), (15, 15, 15), -1)
        kl.cv2.rectangle(top, (90, 58), (110, 82), (255, 255, 255), -1)
        kl.cv2.rectangle(base, (92, 140), (108, 158), (15, 15, 15), -1)

        raw = [[], [], [bmask], []]  # RF-DETR missed all glyphs
        translated = [[], [], [bmask], []]
        prior = np.zeros((200, 200), dtype=np.uint8)
        prior[52:88, 85:115] = 255  # CTD caught only top half

        mask, _text = kl.compose(base, top, raw, translated, prior)
        # Entire bubble should activate via CTD linkage and cover bottom JP stroke too
        self.assertTrue((mask[140:158, 92:108] == 255).all())

    def test_protruding_stroke_traced_without_tracing_shifted_border(self):
        base, top, bmask = self._make_bordered_bubble_pair()
        # Bold JP horizontal bar protruding past left border into light background, erased in top
        kl.cv2.rectangle(base, (34, 96), (95, 104), (15, 15, 15), -1)
        kl.cv2.rectangle(top, (34, 96), (48, 104), (240, 240, 240), -1)
        kl.cv2.rectangle(top, (54, 96), (95, 104), (255, 255, 255), -1)
        # RF-DETR glyph slightly tighter than actual ink tip (stops at x=37 instead of 34)
        glyph = np.zeros((200, 200), dtype=bool)
        glyph[97:103, 37:95] = True

        raw = [[], [glyph], [bmask], []]
        translated = [[], [], [bmask], []]
        prior = np.zeros((200, 200), dtype=np.uint8)

        mask, _text = kl.compose(base, top, raw, translated, prior)
        # Protruding tip at x=34..37 must be traced and covered (no hollow < shell)
        self.assertTrue((mask[97:103, 34:46] == 255).all())
        # Unchanged background far from stroke stays untouched
        self.assertEqual(int(mask[60, 35]), 0)

    def test_shifted_unchanged_art_blocks_false_ctd_but_keeps_real_text(self):
        h, w = 180, 180
        base = np.full((h, w, 3), 245, dtype=np.uint8)
        top = np.full((h, w, 3), 245, dtype=np.uint8)
        # Region 1 (top-left): curved eyelash artwork shifted by (-6, -5) in top (version diff)
        kl.cv2.ellipse(base, (55, 55), (26, 10), -15, 190, 350, (15, 15, 15), 5)
        kl.cv2.ellipse(top, (49, 50), (26, 10), -15, 190, 350, (15, 15, 15), 5)
        # Region 2 (bottom-right): real text replaced (JP vertical bar -> CN cross)
        kl.cv2.rectangle(base, (120, 115), (128, 155), (15, 15, 15), -1)
        kl.cv2.rectangle(top, (112, 130), (152, 138), (15, 15, 15), -1)

        prior = np.zeros((h, w), dtype=np.uint8)
        prior[36:66, 28:82] = 255   # false CTD on eyelash
        prior[110:160, 108:156] = 255  # true CTD on text
        raw = [[], [], [], []]
        translated = [[], [], [], []]

        mask, _text = kl.compose(base, top, raw, translated, prior)
        # Shifted eyelash must be rejected (0 covered), while real text is preserved
        self.assertEqual(int(np.count_nonzero(mask[36:66, 28:82] >= 128)), 0)
        self.assertTrue((mask[115:155, 120:128] == 255).all())

    def test_apply_roma_warp_fixes_global_scale_and_validates_homography(self):
        h, w = 240, 200
        base = np.full((h, w, 3), 240, dtype=np.uint8)
        # Draw structured manga-like grid & shapes so MAE reflects geometric alignment clearly
        for y in range(20, h - 20, 32):
            kl.cv2.line(base, (16, y), (w - 16, y), (25, 25, 25), 3)
        for x in range(20, w - 20, 32):
            kl.cv2.line(base, (x, 16), (x, h - 16), (25, 25, 25), 3)
        # Create `top` by scaling base by 1.02x around center and shifting by (+2, -2)
        cx, cy = w * 0.5, h * 0.5
        M_true = np.float32([
            [1.02, 0.0, cx * (1.0 - 1.02) + 2.0],
            [0.0, 1.02, cy * (1.0 - 1.02) - 2.0],
        ])
        top = kl.cv2.warpAffine(base, M_true, (w, h), flags=kl.cv2.INTER_CUBIC, borderMode=kl.cv2.BORDER_REPLICATE)

        # Build exact RoMa warp_AB grid mapping base coords -> top coords in [-1, 1]
        ph, pw = 60, 50
        yy, xx = np.mgrid[:ph, :pw]
        bx = (xx + 0.5) / pw * w
        by = (yy + 0.5) / ph * h
        tx = M_true[0, 0] * bx + M_true[0, 1] * by + M_true[0, 2]
        ty = M_true[1, 0] * bx + M_true[1, 1] * by + M_true[1, 2]
        warp = np.stack([tx / w * 2.0 - 1.0, ty / h * 2.0 - 1.0], axis=-1).astype(np.float32)
        conf = np.full((ph, pw), 0.95, dtype=np.float32)

        raw = [[], [], [], []]
        aligned = kl._apply_roma_warp(base, top, raw, warp, conf)
        mae_before = float(np.mean(np.abs(base.astype(np.int16) - top.astype(np.int16))))
        mae_after = float(np.mean(np.abs(base.astype(np.int16) - aligned.astype(np.int16))))
        self.assertLess(mae_after, mae_before * 0.35)

        # Extreme homography must be rejected by guard
        bad_H = np.float32([[1.4, 0.0, 0.0], [0.0, 1.4, 0.0], [0.0, 0.0, 1.0]])
        self.assertFalse(kl._is_valid_homography(bad_H, w, h))

    def test_oob_white_warp_border_blocks_cut_strip_without_touching_shared_margin(self):
        h, w = 240, 220
        # Case 1: full-bleed artwork in base; top is cut off on the right 40px (pure white OOB fill).
        base = np.full((h, w, 3), 245, dtype=np.uint8)
        for y in range(10, h - 10, 16):
            kl.cv2.line(base, (0, y), (w - 1, y + 6), (30, 30, 30), 3)
        top = base.copy()
        top[:, w - 40:] = 255  # OOB warp fill
        # Real translated text change inside valid canvas
        kl.cv2.rectangle(base, (40, 80), (75, 115), (255, 255, 255), -1)
        kl.cv2.rectangle(top, (40, 80), (75, 115), (255, 255, 255), -1)
        kl.cv2.rectangle(base, (52, 85), (60, 110), (15, 15, 15), -1)
        kl.cv2.rectangle(top, (46, 94), (68, 102), (15, 15, 15), -1)

        eff_oob = np.zeros((h, w), dtype=bool)
        eff_oob[60:140, w - 55:w - 10] = True  # crosses OOB cut line
        eff_bleed = np.zeros((h, w), dtype=bool)
        eff_bleed[160:200, w - 65:w - 41] = True  # inside valid canvas, unchanged, only dilation touches OOB
        text_real = np.zeros((h, w), dtype=bool)
        text_real[80:115, 40:75] = True

        raw = [[text_real], [eff_oob, eff_bleed], [], []]
        translated = [[], [], [], []]
        prior = np.zeros((h, w), dtype=np.uint8)
        prior[60:140, w - 45:w - 5] = 255
        mask, rev = kl.compose(base, top, raw, translated, prior)
        # OOB strip must have zero mask and zero review_text (so anomaly_fill cannot paint it white)
        self.assertEqual(int(np.count_nonzero(mask[:, w - 40:] >= 128)), 0)
        self.assertEqual(int(np.count_nonzero(rev[:, w - 40:] >= 128)), 0)
        # Dilation-bleed false EFFECT must be rejected
        self.assertEqual(int(np.count_nonzero(mask[160:200, w - 65:w - 41] >= 128)), 0)
        # Real in-canvas text change must remain covered
        self.assertTrue((mask[85:110, 52:60] == 255).all())

        # Case 2: shared white margin on both base & top with an erased margin note in base must NOT be blocked
        base2 = np.full((h, w, 3), 255, dtype=np.uint8)
        for y in range(15, h - 15, 20):
            kl.cv2.line(base2, (0, y), (w - 50, y), (40, 40, 40), 2)
        top2 = base2.copy()
        kl.cv2.rectangle(base2, (w - 30, 90), (w - 16, 135), (15, 15, 15), -1)  # margin JP note erased in top2
        note_m = np.zeros((h, w), dtype=bool)
        note_m[85:140, w - 34:w - 12] = True
        mask2, _ = kl.compose(base2, top2, [[note_m], [], [], []], [[], [], [], []], np.zeros((h, w), np.uint8))
        self.assertTrue((mask2[90:135, w - 30:w - 16] == 255).all())

    def test_zero_strong_orphan_fragments_pruned_while_plain_bubbles_preserved(self):
        h, w = 200, 200
        base, top, bmask = self._make_bordered_bubble_pair(h, w)
        # Real change inside plain white bubble
        kl.cv2.rectangle(base, (92, 78), (104, 122), (15, 15, 15), -1)
        kl.cv2.rectangle(top, (84, 94), (116, 106), (15, 15, 15), -1)
        # Outside bubble: shared thick black line with an unrelated zero-strong fragment next to it
        kl.cv2.line(base, (10, 20), (45, 20), (15, 15, 15), 5)
        kl.cv2.line(top, (10, 20), (45, 20), (15, 15, 15), 5)

        plain_cover = bmask.copy()
        active = plain_cover.copy()
        active[12:17, 15:40] = True  # zero-strong fragment stranded above shared line
        _, strong = kl._strong_ink_mask(
            kl.cv2.cvtColor(base, kl.cv2.COLOR_RGB2GRAY),
            kl.cv2.cvtColor(top, kl.cv2.COLOR_RGB2GRAY),
        )
        pruned = kl._prune_zero_strong_fragments(active, plain_cover, strong)
        # Zero-strong outside fragment removed
        self.assertFalse(pruned[12:17, 15:40].any())
        # Plain bubble interior (including white margins where strong==0) stays 100% intact
        self.assertTrue((pruned[plain_cover]).all())

    def test_retypeset_identical_symbol_on_stationary_bg_not_filtered_as_shifted_art(self):
        h, w = 220, 220
        base = np.full((h, w, 3), 250, dtype=np.uint8)
        # Draw stationary speed-lines background shared identically between base and top
        for y in range(12, h - 12, 14):
            kl.cv2.line(base, (0, y), (w - 1, y + 8), (60, 60, 60), 2)
        top = base.copy()
        # Clear a clean local lane and draw an identical ellipsis dot shifted by (+8, +6) in top
        kl.cv2.rectangle(base, (82, 82), (132, 128), (255, 255, 255), -1)
        kl.cv2.rectangle(top, (82, 82), (132, 128), (255, 255, 255), -1)
        kl.cv2.circle(base, (98, 98), 5, (15, 15, 15), -1)
        kl.cv2.circle(top, (106, 104), 5, (15, 15, 15), -1)
        # Real changed text elsewhere so compose() does not fall back to raw prior when dot is filtered
        kl.cv2.rectangle(base, (160, 155), (168, 195), (15, 15, 15), -1)
        kl.cv2.rectangle(top, (150, 170), (190, 178), (15, 15, 15), -1)

        prior = np.zeros((h, w), dtype=np.uint8)
        prior[90:114, 90:116] = 255
        prior[150:200, 145:195] = 255
        mask, _text = kl.compose(base, top, [[], [], [], []], [[], [], [], []], prior)
        # Both the original dot and the re-typeset dot must be covered (not rejected as shifted art)
        self.assertTrue((mask[95:102, 95:102] == 255).all())
        self.assertTrue((mask[101:108, 103:110] == 255).all())

        # By contrast, if the ENTIRE textured panel truly shifted by (+8, +6), reject the dot patch
        M = np.float32([[1.0, 0.0, 8.0], [0.0, 1.0, 6.0]])
        top_shifted = kl.cv2.warpAffine(base, M, (w, h), borderMode=kl.cv2.BORDER_REPLICATE)
        # Clear shifted copy of the bottom-right text and replace with distinct CN horizontal bar
        kl.cv2.rectangle(top_shifted, (148, 150), (195, 205), (255, 255, 255), -1)
        kl.cv2.rectangle(top_shifted, (150, 170), (190, 178), (15, 15, 15), -1)
        mask_shifted, _ = kl.compose(base, top_shifted, [[], [], [], []], [[], [], [], []], prior)
        self.assertEqual(int(np.count_nonzero(mask_shifted[90:114, 90:116] >= 128)), 0)

    def test_border_crossing_prior_bridges_strong_slit_without_eating_clean_border(self):
        base, top, bmask = self._make_bordered_bubble_pair(200, 200)
        # Active text inside bubble so plain_cover activates
        kl.cv2.rectangle(base, (90, 90), (105, 120), (15, 15, 15), -1)
        kl.cv2.rectangle(top, (85, 98), (112, 112), (15, 15, 15), -1)
        # Simulate border-crossing text where JP & CN overlap on the inner wall (blocking cn_only from inside)
        # while JP extends past the left border and top erases the border-rim slice inside bmask.
        kl.cv2.rectangle(base, (36, 92), (66, 110), (15, 15, 15), -1)
        kl.cv2.rectangle(top, (36, 92), (55, 110), (255, 255, 255), -1)
        kl.cv2.rectangle(top, (56, 92), (66, 110), (15, 15, 15), -1)

        glyph_in = np.zeros((200, 200), dtype=bool)
        glyph_in[90:120, 90:105] = True
        prior = np.zeros((200, 200), dtype=np.uint8)
        prior[90:112, 34:68] = 255

        mask, _ = kl.compose(base, top, [[], [glyph_in], [bmask], []], [[], [], [bmask], []], prior)
        # Border-rim slice inside bmask (x=50..53, where base had dark JP stroke and top is white) must be bridged
        self.assertTrue((mask[96:106, 50:53] == 255).all())
        # Clean right border untouched
        self.assertEqual(int(mask[100, 150]), 0)

    def test_non_plain_room_does_not_suppress_prior_in_eroded_rim(self):
        # Screentone background where RF-DETR falsely tags white-outlined text as a narrow non-plain bubble.
        h, w = 220, 220
        base = np.full((h, w, 3), 150, dtype=np.uint8)
        base[::2, ::2] = 195
        top = base.copy()
        # Original JP text with white halo sits slightly left of CN text inside narrow non-plain bubble waist
        kl.cv2.rectangle(base, (72, 60), (96, 150), (255, 255, 255), -1)
        kl.cv2.rectangle(base, (75, 102), (82, 118), (15, 15, 15), -1)  # JP leftover in parent\core rim
        # CN text slightly to the right
        kl.cv2.rectangle(top, (82, 60), (104, 150), (255, 255, 255), -1)
        kl.cv2.rectangle(top, (86, 70), (98, 140), (15, 15, 15), -1)

        # Narrow non-plain bubble mask covering the text region (pinches thin at y=98..122 so core shrinks away)
        bmask = np.zeros((h, w), dtype=bool)
        bmask[60:150, 74:102] = True
        bmask[98:122, 83:102] = False  # narrow 9px waist (x=74..83) -> eroded away in core!
        cn_glyph = np.zeros((h, w), dtype=bool)
        cn_glyph[68:142, 84:100] = True
        prior = np.zeros((h, w), dtype=np.uint8)
        prior[60:150, 72:102] = 255  # CTD catches both JP leftover and CN text

        mask, _ = kl.compose(base, top, [[], [], [bmask], []], [[cn_glyph], [], [bmask], []], prior)
        # JP leftover ink & white halo in parent\core waist (y=102..118, x=75..82) must NOT be suppressed
        self.assertTrue((mask[102:118, 75:82] == 255).all())
        # Unchanged screentone inside a large non-plain room must NOT be blindly filled by CTD prior
        b_big = np.zeros((h, w), dtype=bool)
        b_big[30:190, 120:200] = True
        kl.cv2.rectangle(base, (150, 50), (170, 70), (15, 15, 15), -1)
        kl.cv2.rectangle(top, (150, 50), (170, 70), (255, 255, 255), -1)
        prior2 = np.zeros((h, w), dtype=np.uint8)
        prior2[35:185, 125:195] = 255
        mask2, _ = kl.compose(base, top, [[], [], [b_big], []], [[], [], [b_big], []], prior2)
        self.assertTrue((mask2[52:68, 152:168] == 255).all())
        self.assertEqual(int(np.count_nonzero(mask2[120:175, 130:190] >= 128)), 0)

    def test_white_halo_rim_absorbs_outer_outline_without_leaking_on_screentone(self):
        h, w = 160, 160
        base = np.full((h, w, 3), 155, dtype=np.uint8)
        base[::2, ::2] = 190
        top = base.copy()
        # Original JP stroke with wide white outer halo (extending 6px past black stroke) on screentone
        kl.cv2.rectangle(base, (56, 56), (92, 92), (252, 252, 252), -1)
        kl.cv2.rectangle(base, (64, 64), (84, 84), (15, 15, 15), -1)
        # Detection mask covers only the inner black stroke so r+1 dilation leaves 2px white halo rim outside
        glyph = np.zeros((h, w), dtype=bool)
        glyph[64:84, 64:84] = True
        mask, _ = kl.compose(base, top, [[glyph], [], [], []], [[], [], [], []], np.zeros((h, w), np.uint8))
        # Outer white halo edge at x=58..61 (3px outside r+1 glyph mask at x=61) must be absorbed
        self.assertTrue((mask[66:82, 58:61] == 255).all())
        # Surrounding unchanged screentone remains completely untouched
        self.assertEqual(int(np.count_nonzero(mask[20:45, 20:140] >= 128)), 0)

    def test_apply_roma_warp_preserves_1px_glyph_exclusion_with_inter_area(self):
        h, w = 240, 200
        ph, pw = 20, 16  # 12x downsampling where naive uint8 resize drops 1px lines
        base = np.full((h, w, 3), 240, dtype=np.uint8)
        top = base.copy()
        glyph = np.zeros((h, w), dtype=bool)
        glyph[120, :] = True  # single 1px horizontal stroke at py == 10

        yy, xx = np.mgrid[:ph, :pw]
        nx = (xx + 0.5) / pw * 2.0 - 1.0
        ny = (yy + 0.5) / ph * 2.0 - 1.0
        warp = np.stack([nx, ny], axis=-1).astype(np.float32)
        conf = np.full((ph, pw), 0.95, dtype=np.float32)

        captured_pts = []
        orig_find_homography = kl.cv2.findHomography

        def _spy_find_homography(src, dst, *args, **kwargs):
            captured_pts.append(dst.copy())
            return orig_find_homography(src, dst, *args, **kwargs)

        with mock.patch.object(kl.cv2, 'findHomography', side_effect=_spy_find_homography):
            kl._apply_roma_warp(base, top, [[glyph], [], [], []], warp, conf)

        self.assertEqual(len(captured_pts), 1)
        pts_y = captured_pts[0][:, 1]
        # Row py=10 spans y in [120, 132); its center is 126.0 and must be fully excluded.
        self.assertFalse(np.any((pts_y >= 120.0) & (pts_y < 132.0)))

    def test_apply_roma_warp_narrow_image_returns_without_empty_mean_warning(self):
        h, w = 240, 2
        ph, pw = 160, 4
        base = np.full((h, w, 3), 240, dtype=np.uint8)
        top = np.full((h, w, 3), 235, dtype=np.uint8)
        yy, xx = np.mgrid[:ph, :pw]
        nx = (xx + 0.5) / pw * 2.0 - 1.0
        ny = (yy + 0.5) / ph * 2.0 - 1.0
        warp = np.stack([nx, ny], axis=-1).astype(np.float32)
        conf = np.zeros((ph, pw), dtype=np.float32)
        # 160 valid matches (>= 128) in sub-column 1 that drop out when resized to width=2.
        conf[:, 1] = 0.95

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always', RuntimeWarning)
            out = kl._apply_roma_warp(base, top, [[], [], [], []], warp, conf)

        self.assertTrue(np.array_equal(out, top))
        self.assertFalse(any(issubclass(w_item.category, RuntimeWarning) for w_item in caught))

    def test_detector_roi_warp_matches_full_warp_pixel_exact(self):
        rng = np.random.default_rng(42)
        for h, w in ((1920, 1350), (1400, 2000), (600, 420)):
            mh, mw = 480, 480
            factor = mh / max(h, w)
            M_full = np.float32([[factor, 0.0, (factor - 1.0) / 2.0], [0.0, factor, (factor - 1.0) / 2.0]])
            # Case A: interior positive blob surrounded by negative logits
            m1 = np.full((mh, mw), -2.5, dtype=np.float32)
            m1[120:165, 80:140] = rng.uniform(0.1, 3.0, size=(45, 60)).astype(np.float32)
            # Case B: top-left & bottom-right border-touching logits (exercises BORDER_REPLICATE)
            m2 = np.full((mh, mw), -1.2, dtype=np.float32)
            m2[0:18, 0:24] = 2.0
            m2[mh - 12:mh, mw - 15:mw] = 1.5
            # Case C: all negative (empty)
            m3 = np.full((mh, mw), -0.5, dtype=np.float32)

            for m in (m1, m2, m3):
                full_expected = kl.cv2.warpAffine(
                    m,
                    M_full,
                    (w, h),
                    flags=kl.cv2.INTER_LINEAR | kl.cv2.WARP_INVERSE_MAP,
                    borderMode=kl.cv2.BORDER_REPLICATE,
                ) > 0
                roi = kl._upsample_mask_roi(m, h, w)
                full_from_roi = np.zeros((h, w), dtype=bool)
                if roi is not None:
                    sub, (y0, y1, x0, x1) = roi
                    full_from_roi[y0:y1, x0:x1] = sub
                self.assertTrue(
                    np.array_equal(full_from_roi, full_expected),
                    f'ROI warp mismatch for shape {(h, w)}',
                )

    def test_compose_and_roma_warp_roi_matches_full_masks_pixel_exact(self):
        h, w = 240, 220
        base = np.full((h, w, 3), 240, dtype=np.uint8)
        top = np.full((h, w, 3), 240, dtype=np.uint8)
        # Background lines for RoMa alignment
        for y in range(16, h - 16, 28):
            kl.cv2.line(base, (10, y), (w - 10, y), (45, 45, 45), 2)
        for x in range(16, w - 16, 28):
            kl.cv2.line(base, (x, 10), (x, h - 10), (45, 45, 45), 2)
        top = base.copy()
        # Plain white bubble with outline & protruding stroke
        for img in (base, top):
            kl.cv2.ellipse(img, (75, 95), (38, 52), 0, 0, 360, (255, 255, 255), -1)
            kl.cv2.ellipse(img, (75, 95), (38, 52), 0, 0, 360, (20, 20, 20), 4)
        kl.cv2.rectangle(base, (28, 90), (85, 100), (15, 15, 15), -1)
        kl.cv2.rectangle(top, (28, 90), (35, 100), (240, 240, 240), -1)
        kl.cv2.rectangle(top, (65, 84), (88, 108), (15, 15, 15), -1)
        # Outside text replacement on right half
        kl.cv2.rectangle(base, (150, 140), (162, 185), (15, 15, 15), -1)
        kl.cv2.rectangle(top, (142, 156), (176, 168), (15, 15, 15), -1)

        bmask = np.zeros((h, w), dtype=bool)
        bmask_u8 = np.zeros((h, w), dtype=np.uint8)
        kl.cv2.ellipse(bmask_u8, (75, 95), (38, 52), 0, 0, 360, 1, -1)
        bmask = bmask_u8 > 0
        g_in = np.zeros((h, w), dtype=bool)
        g_in[90:100, 30:85] = True
        g_out = np.zeros((h, w), dtype=bool)
        g_out[140:185, 142:176] = True
        p1 = np.zeros((h, w), dtype=bool)
        p1[8:120, 8:212] = True
        p2 = np.zeros((h, w), dtype=bool)
        p2[122:232, 8:212] = True

        raw_full = [[g_out], [g_in], [bmask], [p1, p2]]
        trans_full = [[g_out], [], [bmask], []]
        raw_roi = [[kl._as_roi(m) for m in grp] for grp in raw_full]
        trans_roi = [[kl._as_roi(m) for m in grp] for grp in trans_full]

        prior = np.zeros((h, w), dtype=np.uint8)
        prior[138:188, 140:178] = 255

        mask_full, text_full = kl.compose(base, top, raw_full, trans_full, prior)
        mask_roi, text_roi = kl.compose(base, top, raw_roi, trans_roi, prior)
        self.assertTrue(np.array_equal(mask_full, mask_roi))
        self.assertTrue(np.array_equal(text_full, text_roi))

        # Verify _apply_roma_warp with per-panel shift on full vs ROI masks
        top_shifted = base.copy()
        M_shift = np.float32([[1.0, 0.0, 2.0], [0.0, 1.0, -2.0]])
        top_shifted = kl.cv2.warpAffine(
            base, M_shift, (w, h), flags=kl.cv2.INTER_CUBIC, borderMode=kl.cv2.BORDER_REPLICATE
        )
        ph, pw = 60, 55
        yy, xx = np.mgrid[:ph, :pw]
        bx = (xx + 0.5) / pw * w
        by = (yy + 0.5) / ph * h
        tx = bx + 2.0
        ty = by - 2.0
        warp = np.stack([tx / w * 2.0 - 1.0, ty / h * 2.0 - 1.0], axis=-1).astype(np.float32)
        conf = np.full((ph, pw), 0.95, dtype=np.float32)

        warped_full = kl._apply_roma_warp(base, top_shifted, raw_full, warp, conf)
        warped_roi = kl._apply_roma_warp(base, top_shifted, raw_roi, warp, conf)
        self.assertTrue(np.array_equal(warped_full, warped_roi))


class CheckDependenciesTests(unittest.TestCase):
    def test_check_dependencies_returns_zero_when_all_present(self):
        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()
        with mock.patch('importlib.util.find_spec', return_value=object()) as find_spec_mock, \
             contextlib.redirect_stdout(stdout_buf), \
             contextlib.redirect_stderr(stderr_buf):
            rc = kl.check_dependencies()

        self.assertEqual(rc, 0)
        self.assertEqual(stdout_buf.getvalue().strip(), 'OK')
        self.assertEqual(stderr_buf.getvalue(), '')
        checked = [call.args[0] for call in find_spec_mock.call_args_list]
        self.assertEqual(
            checked,
            ['torch', 'torchvision', 'einops', 'rich', 'rfdetr', 'safetensors', 'cv2', 'numpy'],
        )

    def test_check_dependencies_returns_two_when_modules_missing(self):
        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()

        def fake_find_spec(mod):
            return None if mod in ('torch', 'cv2') else object()

        with mock.patch('importlib.util.find_spec', side_effect=fake_find_spec), \
             contextlib.redirect_stdout(stdout_buf), \
             contextlib.redirect_stderr(stderr_buf):
            rc = kl.check_dependencies()

        self.assertEqual(rc, 2)
        self.assertEqual(stdout_buf.getvalue(), '')
        stderr_text = stderr_buf.getvalue()
        self.assertIn('MISSING_DEPS: torch, cv2 (opencv-python)', stderr_text)
        self.assertIn("No module named 'torch'", stderr_text)
        self.assertIn("No module named 'cv2'", stderr_text)


class KoharuWeightCompatTests(unittest.TestCase):
    def test_load_weights_allows_missing_kp_active_mask_buffer(self):
        class _Net:
            def load_state_dict(self, _state, strict=True):
                self.strict = strict
                return ['backbone._kp_active_mask'], []

        net = _Net()
        with mock.patch.object(runtime_mod, 'load_file', return_value={'w': 1}):
            kl._load_koharu_weights(net, 'koharu.safetensors')
        self.assertFalse(net.strict)

    def test_load_weights_rejects_unexpected_or_other_missing_keys(self):
        class _Net:
            def load_state_dict(self, _state, strict=True):
                return ['backbone.weight'], ['extra.key']

        with mock.patch.object(runtime_mod, 'load_file', return_value={}), self.assertRaises(RuntimeError):
            kl._load_koharu_weights(_Net(), 'koharu.safetensors')


class MpsFallbackAndRoMaDtypeTests(unittest.TestCase):
    def setUp(self):
        self._orig_roma_device = runtime_mod._ROMA_DEVICE
        runtime_mod._ROMA_DEVICE = 'cpu'

    def tearDown(self):
        runtime_mod._ROMA_DEVICE = self._orig_roma_device

    def test_refine_mps_fallback_on_runtime_and_type_errors(self):
        class _MpsFailRoMa(_FakeRoMa):
            def __init__(self, exc):
                super().__init__(fail_first_oom=False)
                self._exc = exc

            def match(self, base, top):
                if self.match_calls == 0:
                    self.match_calls += 1
                    raise self._exc
                return super().match(base, top)

        for exc in (RuntimeError('generic kernel failure'), TypeError('unsupported bfloat16')):
            detector = _FakeDetector(device='cpu')
            detector._on_device = 'mps'
            roma = _MpsFailRoMa(exc)
            base = np.zeros((4, 4, 3), dtype=np.uint8)
            stderr_buf = io.StringIO()
            with mock.patch.object(runtime_mod, 'load_roma', return_value=roma), \
                 mock.patch.object(runtime_mod, '_resolve_device', return_value='mps'), \
                 mock.patch.object(runtime_mod, '_release_cuda'), \
                 mock.patch.object(runtime_mod, '_set_roma_device') as set_dev, \
                 mock.patch.object(align_mod, '_apply_roma_warp', side_effect=lambda b, *_a: b), \
                 contextlib.redirect_stderr(stderr_buf):
                out = kl.refine(base, base.copy(), [[], [], [], []], Path('.'), detector=detector)
            self.assertEqual(out.shape, base.shape)
            self.assertEqual(roma.match_calls, 2)
            self.assertIn('@KHL_LOG', stderr_buf.getvalue())
            self.assertIn('roma_oom_downgrade', stderr_buf.getvalue())
            self.assertIn('cpu', detector.moves)
            set_dev.assert_any_call('cpu')

    def test_detector_detect_mps_fallback_to_cpu(self):
        class _FakeInputTensor:
            def __init__(self, device='cpu'):
                self.device = device

            def to(self, dev):
                return _FakeInputTensor(str(dev))

            def float(self):
                return self

            def new_tensor(self, _val):
                return self

            def __sub__(self, _other):
                return self

            def __truediv__(self, _other):
                return self

            def permute(self, *_dims):
                return self

            def unsqueeze(self, _dim):
                return self

        class _FakeNet:
            def __init__(self):
                self.calls = 0
                self.moved = []

            def to(self, dev):
                self.moved.append(str(dev))
                return self

            def __call__(self, x):
                self.calls += 1
                if self.calls == 1:
                    raise RuntimeError('metal backend error')
                self.last_input_device = getattr(x, 'device', None)
                return {'pred_logits': [np.zeros((1, 4))], 'pred_masks': [np.zeros((1, 4, 4))]}

        det = object.__new__(kl.Detector)
        det.device = 'mps'
        det._on_device = 'mps'
        det.net = _FakeNet()
        det._prepare_canvas = lambda rgb: (np.zeros((8, 8, 3), dtype=np.uint8), rgb.shape[0], rgb.shape[1])
        det._extract_kept_masks = lambda _logits, _masks: []
        stderr_buf = io.StringIO()
        with mock.patch.object(runtime_mod, '_release_cuda'), \
             mock.patch.object(kl.torch, 'from_numpy', side_effect=lambda _arr: _FakeInputTensor()), \
             contextlib.redirect_stderr(stderr_buf):
            result = det.detect(np.zeros((8, 8, 3), dtype=np.uint8))
        self.assertEqual(det.device, 'cpu')
        self.assertEqual(det._on_device, 'cpu')
        self.assertEqual(det.net.calls, 2)
        self.assertEqual(det.net.last_input_device, 'cpu')
        self.assertEqual(result, [[], [], [], []])
        self.assertIn('detector_mps_fallback_cpu', stderr_buf.getvalue())

    def test_romav2_wrap_model_keeps_fp32_on_non_cuda(self):
        roma_src = str(_SCRIPTS_DIR / 'vision' / 'roma' / 'src')
        added = roma_src not in sys.path
        if added:
            sys.path.insert(0, roma_src)
        try:
            import romav2.features as rf
            import romav2.device as rd
        finally:
            if added and roma_src in sys.path:
                sys.path.remove(roma_src)

        for dev_str in ('cpu', 'mps'):
            model = kl.torch.nn.Linear(2, 2)
            with mock.patch.object(rf, 'device', kl.torch.device(dev_str)), \
                 mock.patch.object(rd, 'device', kl.torch.device(dev_str)):
                wrapped = rf.wrap_model(
                    model,
                    normalizer=lambda x: x,
                    patch_size=1,
                    enable_amp=True,
                    frozen=True,
                    normalize_feats=False,
                    func=lambda x: [x],
                )
            self.assertEqual(wrapped.weight.dtype, kl.torch.float32)


class Khl1ProtocolOptionsTests(unittest.TestCase):
    def _parse_logs(self, stderr_text):
        records = []
        for line in stderr_text.splitlines():
            if line.startswith('@KHL_LOG '):
                records.append(kl.json.loads(line[len('@KHL_LOG '):]))
        return records

    def _unpack_response(self, data, w, h):
        magic, gpu_flag, raw_objs, top_objs = struct.unpack('<4sIII', data[:16])
        body = data[16:]
        stride = w * h
        out_top = np.frombuffer(body[:stride * 3], dtype=np.uint8).reshape(h, w, 3)
        mask = np.frombuffer(body[stride * 3:stride * 4], dtype=np.uint8).reshape(h, w)
        text = np.frombuffer(body[stride * 4:stride * 5], dtype=np.uint8).reshape(h, w)
        return (magic, gpu_flag, raw_objs, top_objs), out_top, mask, text

    def test_flag_constants_and_parse_align_options_clamps_unknown(self):
        self.assertEqual(kl.FLAG_ROMA, 1)
        self.assertEqual(kl.FLAG_ALIGN_ONLY, 2)
        self.assertEqual(kl.FLAG_NATIVE_TOP, 4)
        self.assertEqual(kl.FLAG_ALIGN_OPTIONS, 8)
        parsed = kl._parse_align_options(struct.pack('<BBBBBBBB', 3, 2, 1, 3, 2, 0, 1, 9))
        self.assertEqual(parsed, {
            'warp_mode': 3, 'nonrigid_strength': 2, 'resample_filter': 1,
            'tone_match': 3, 'sharpen_level': 2, 'mask_expand': 0,
            'mask_coverage': 1,
        })
        clamped = kl._parse_align_options(struct.pack('<BBBBBBBB', 99, 99, 99, 99, 99, 99, 255, 255))
        self.assertEqual(clamped, {
            'warp_mode': 0, 'nonrigid_strength': 1, 'resample_filter': 0,
            'tone_match': 0, 'sharpen_level': 0, 'mask_expand': 1,
            'mask_coverage': 0,
        })

    def test_serve_legacy_flags_0_to_3_and_invalid_top_geometry(self):
        w, h = 4, 4
        zero_mask = np.zeros((h, w), dtype=np.uint8)
        for flags in (0, 1, 2, 3):
            payload = struct.pack('<III', w, h, flags) + bytes(w * h * 7)
            writer = io.BytesIO()
            err_buf = io.StringIO()
            out_buf = io.StringIO()
            det = _FakeDetector(device='cpu')
            refined = np.full((h, w, 3), 33, dtype=np.uint8)
            with mock.patch.object(kl, 'Detector', return_value=det), \
                 mock.patch.object(kl, 'refine', return_value=refined), \
                 mock.patch.object(kl, 'compose', return_value=(zero_mask, zero_mask)), \
                 contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
                kl.serve(Path('.'), io.BytesIO(payload), writer)
            self.assertEqual(out_buf.getvalue(), '')
            hdr, out_top, _m, _t = self._unpack_response(writer.getvalue(), w, h)
            self.assertEqual(hdr[0], b'KHL1')
            self.assertEqual(out_top.shape, (h, w, 3))
            logs = self._parse_logs(err_buf.getvalue())
            self.assertEqual(len(logs), 1)
            self.assertEqual(logs[0]['warp_mode'], 0)
            self.assertEqual(logs[0]['mask_expand'], 1)

        bad_payload = struct.pack('<IIIII', 4, 4, kl.FLAG_NATIVE_TOP, 0, 4)
        with mock.patch.object(kl, 'Detector', return_value=_FakeDetector(device='cpu')):
            with self.assertRaises(ValueError):
                kl.serve(Path('.'), io.BytesIO(bad_payload), io.BytesIO())

    def test_serve_native_top_options_oob_base_fill_and_structured_logs(self):
        w, h, tw, th = 8, 6, 4, 6
        base = np.full((h, w, 3), 40, dtype=np.uint8)
        top_native = np.full((th, tw, 3), 200, dtype=np.uint8)
        prior = np.zeros((h, w), dtype=np.uint8)
        opts_bytes = struct.pack('<BBBBBBBB', 2, 0, 1, 0, 0, 2, 1, 0)
        flags = kl.FLAG_ROMA | kl.FLAG_NATIVE_TOP | kl.FLAG_ALIGN_OPTIONS
        payload = (
            struct.pack('<III', w, h, flags)
            + struct.pack('<II', tw, th)
            + opts_bytes
            + base.tobytes() + top_native.tobytes() + prior.tobytes()
        )
        in_bounds = np.ones((h, w), dtype=bool)
        in_bounds[:, -2:] = False
        aligned_top = np.full((h, w, 3), 180, dtype=np.uint8)
        aligned_top[:, -2:] = 255
        metrics = {'mode': 'homography', 'p90_res': 1.2, 'grad_before': 0.5, 'grad_after': 0.91, 'panel_hits': 1, 'in_bounds_pct': 75.0}
        seen_refine = {}
        seen_compose = {}

        def _fake_refine(b, t, _raw, _root, detector=None, options=None, return_bounds=False):
            seen_refine['top_shape'] = t.shape
            seen_refine['options'] = dict(options)
            return (aligned_top.copy(), in_bounds.copy(), dict(metrics)) if return_bounds else aligned_top.copy()

        def _fake_compose(_b, _t, _r, _tr, _p, valid_bounds=None, mask_expand=1, mask_coverage=0):
            seen_compose['valid_bounds'] = valid_bounds
            seen_compose['mask_expand'] = mask_expand
            seen_compose['mask_coverage'] = mask_coverage
            return np.zeros((h, w), dtype=np.uint8), np.zeros((h, w), dtype=np.uint8)

        writer = io.BytesIO()
        err_buf = io.StringIO()
        with mock.patch.object(kl, 'Detector', return_value=_FakeDetector(device='cpu')), \
             mock.patch.object(kl, 'refine', side_effect=_fake_refine), \
             mock.patch.object(kl, 'compose', side_effect=_fake_compose), \
             contextlib.redirect_stderr(err_buf):
            kl.serve(Path('.'), io.BytesIO(payload), writer)

        self.assertEqual(seen_refine['top_shape'], (th, tw, 3))
        self.assertEqual(seen_refine['options']['warp_mode'], 2)
        self.assertEqual(seen_refine['options']['mask_expand'], 2)
        self.assertEqual(seen_refine['options']['mask_coverage'], 1)
        self.assertTrue(np.array_equal(seen_compose['valid_bounds'], in_bounds))
        self.assertEqual(seen_compose['mask_expand'], 2)
        self.assertEqual(seen_compose['mask_coverage'], 1)
        _hdr, out_top, _m, _t = self._unpack_response(writer.getvalue(), w, h)
        # OOB right 2 columns filled with base (40), in-bounds preserved (180)
        self.assertTrue((out_top[:, -2:] == 40).all())
        self.assertTrue((out_top[:, :-2] == 180).all())
        logs = self._parse_logs(err_buf.getvalue())
        self.assertEqual(logs[-1]['event'], 'page_done')
        for key in ('warp_mode', 'strength', 'resample', 'tone_match', 'sharpen', 'mask_expand', 'mask_coverage',
                    'mode', 'p90_res', 'grad_before', 'grad_after', 'in_bounds_pct', 'panel_hits', 'tone_status'):
            self.assertIn(key, logs[-1])

    def test_serve_native_top_without_roma_center_resizes_and_fills_oob(self):
        w, h, tw, th = 10, 6, 4, 6
        base = np.full((h, w, 3), 55, dtype=np.uint8)
        top_native = np.full((th, tw, 3), 210, dtype=np.uint8)
        prior = np.zeros((h, w), dtype=np.uint8)
        flags = kl.FLAG_ALIGN_ONLY | kl.FLAG_NATIVE_TOP
        payload = struct.pack('<III', w, h, flags) + struct.pack('<II', tw, th) + base.tobytes() + top_native.tobytes() + prior.tobytes()
        writer = io.BytesIO()
        err_buf = io.StringIO()
        with mock.patch.object(kl, 'Detector', return_value=_FakeDetector(device='cpu')), \
             contextlib.redirect_stderr(err_buf):
            kl.serve(Path('.'), io.BytesIO(payload), writer)
        _hdr, out_top, _m, _t = self._unpack_response(writer.getvalue(), w, h)
        self.assertTrue((out_top[:, :3] == 55).all())
        self.assertTrue((out_top[:, 7:] == 55).all())
        self.assertTrue((out_top[:, 3:7] == 210).all())
        logs = self._parse_logs(err_buf.getvalue())
        self.assertEqual(logs[-1]['event'], 'koharu_align_only_done')
        self.assertEqual(logs[-1]['mode'], 'center_resize')
        self.assertAlmostEqual(logs[-1]['in_bounds_pct'], 40.0, places=1)


@unittest.skipUnless(hasattr(kl.cv2, 'findContours'), 'requires real OpenCV')
class AlignmentAndEnhancementTests(unittest.TestCase):
    def _make_grid_page(self, h=280, w=220):
        img = np.full((h, w, 3), 246, dtype=np.uint8)
        for y in range(20, h - 20, 26):
            kl.cv2.line(img, (14, y), (w - 14, y), (22, 22, 22), 3)
        for x in range(20, w - 20, 26):
            kl.cv2.line(img, (x, 14), (x, h - 14), (22, 22, 22), 3)
        kl.cv2.circle(img, (w // 2, h // 2), 36, (25, 25, 25), 3)
        return img

    def test_grad_cosine_score_is_illumination_invariant_and_rejects_shifted(self):
        base = self._make_grid_page(240, 200)
        washed = np.clip(base.astype(np.float32) * 0.65 + 62.0, 0, 255).astype(np.uint8)
        shifted = np.roll(base, 6, axis=1)
        ax, ay = kl._precompute_grad_half(kl.cv2.cvtColor(base, kl.cv2.COLOR_RGB2GRAY))
        full_mask = np.ones(ax.shape, dtype=bool)
        self.assertGreater(kl._grad_cosine_score_half(ax, ay, kl.cv2.cvtColor(washed, kl.cv2.COLOR_RGB2GRAY), full_mask), 0.98)
        self.assertLess(kl._grad_cosine_score_half(ax, ay, kl.cv2.cvtColor(shifted, kl.cv2.COLOR_RGB2GRAY), full_mask), 0.35)
        tiny_mask = np.zeros(ax.shape, dtype=bool)
        tiny_mask[:3, :3] = True
        self.assertEqual(kl._grad_cosine_score_half(ax, ay, kl.cv2.cvtColor(washed, kl.cv2.COLOR_RGB2GRAY), tiny_mask), 0.0)

    def test_homography_dims_validator_and_native_top_large_displacement(self):
        h, w = 320, 240
        th, tw = 220, 180
        base = self._make_grid_page(h, w)
        # Native top is scaled (0.72x, 0.70x) and shifted by (+24, -18) base pixels (>10% displacement!)
        M_b2t = np.float64([[0.72, 0.0, -18.0], [0.0, 0.70, 12.0], [0.0, 0.0, 1.0]])
        top_native = kl.cv2.warpPerspective(
            base, M_b2t, (tw, th), flags=kl.cv2.INTER_CUBIC, borderMode=kl.cv2.BORDER_CONSTANT, borderValue=(255, 255, 255)
        )
        ph, pw = 64, 48
        yy, xx = np.mgrid[:ph, :pw]
        bx = (xx + 0.5) / pw * w - 0.5
        by = (yy + 0.5) / ph * h - 0.5
        tx = M_b2t[0, 0] * bx + M_b2t[0, 2]
        ty = M_b2t[1, 1] * by + M_b2t[1, 2]
        warp = np.stack([(tx + 0.5) / tw * 2.0 - 1.0, (ty + 0.5) / th * 2.0 - 1.0], axis=-1).astype(np.float32)
        conf = np.full((ph, pw), 0.95, dtype=np.float32)

        aligned, ib, metrics = kl._apply_roma_warp_with_bounds(
            base, top_native, [[], [], [], []], warp, conf, warp_mode=kl.WARP_AUTO, resample_filter=kl.RESAMPLE_LANCZOS4
        )
        self.assertEqual(aligned.shape, (h, w, 3))
        self.assertEqual(metrics['mode'], 'homography')
        self.assertGreater(metrics['grad_after'], 0.90)
        # Left ~25px of base map to tx < 0 -> exact OOB must be False there, True in interior
        self.assertFalse(ib[h // 2, 5])
        self.assertTrue(ib[h // 2, w // 2])
        self.assertLess(float(np.mean(np.abs(base[ib].astype(np.int16) - aligned[ib].astype(np.int16)))), 12.0)

        # Validator rejects flipped orientation, extreme area, and off-canvas shift
        flip_H = np.float64([[-1.0, 0.0, w], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        huge_H = np.float64([[2.5, 0.0, 0.0], [0.0, 2.5, 0.0], [0.0, 0.0, 1.0]])
        away_H = np.float64([[1.0, 0.0, w * 0.8], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        self.assertFalse(kl._is_valid_homography_for_dims(flip_H, tw, th, w, h))
        self.assertFalse(kl._is_valid_homography_for_dims(huge_H, tw, th, w, h))
        self.assertFalse(kl._is_valid_homography_for_dims(away_H, tw, th, w, h))

    def test_smooth_nonrigid_fixes_curved_distortion_across_modes_and_strengths(self):
        h, w = 280, 220
        base = self._make_grid_page(h, w)
        yy_f, xx_f = np.mgrid[:h, :w].astype(np.float32)
        bend = 8.0 * np.sin(np.pi * yy_f / h)
        # Forward-deformed top: pixel (x, y) in top samples base at (x - bend, y), so base (x, y) maps to top (x + bend, y)
        top_bent = kl.cv2.remap(
            base, xx_f - bend, yy_f, interpolation=kl.cv2.INTER_CUBIC, borderMode=kl.cv2.BORDER_REPLICATE
        )
        ph, pw = 70, 55
        yy, xx = np.mgrid[:ph, :pw]
        bx = (xx + 0.5) / pw * w - 0.5
        by = (yy + 0.5) / ph * h - 0.5
        tx = bx + 8.0 * np.sin(np.pi * by / h)
        warp = np.stack([(tx + 0.5) / w * 2.0 - 1.0, (by + 0.5) / h * 2.0 - 1.0], axis=-1).astype(np.float32)
        conf = np.full((ph, pw), 0.95, dtype=np.float32)

        out_h, _ib_h, m_h = kl._apply_roma_warp_with_bounds(
            base, top_bent, [[], [], [], []], warp, conf, warp_mode=kl.WARP_GLOBAL_H
        )
        out_auto, ib_a, m_auto = kl._apply_roma_warp_with_bounds(
            base, top_bent, [[], [], [], []], warp, conf, warp_mode=kl.WARP_AUTO, nonrigid_strength=1
        )
        self.assertNotEqual(m_h['mode'], 'smooth_nonrigid')
        self.assertEqual(m_auto['mode'], 'smooth_nonrigid')
        self.assertGreater(m_auto['p90_res'], 2.0)
        self.assertGreater(m_auto['grad_after'], m_h['grad_after'] + 0.08)
        mae_h = float(np.mean(np.abs(base[ib_a].astype(np.int16) - out_h[ib_a].astype(np.int16))))
        mae_a = float(np.mean(np.abs(base[ib_a].astype(np.int16) - out_auto[ib_a].astype(np.int16))))
        self.assertLess(mae_a, mae_h * 0.45)

        for strength in (0, 1, 2):
            for filt in (kl.RESAMPLE_LANCZOS4, kl.RESAMPLE_CUBIC):
                _o, _ib, m_nr = kl._apply_roma_warp_with_bounds(
                    base, top_bent, [[], [], [], []], warp, conf,
                    warp_mode=kl.WARP_SMOOTH_NONRIGID, nonrigid_strength=strength, resample_filter=filt,
                )
                self.assertEqual(m_nr['mode'], 'smooth_nonrigid')
                self.assertGreater(m_nr['grad_after'], 0.85)

    def test_per_panel_affine_refinement_from_native_top_respects_warp_mode(self):
        h, w = 300, 240
        th, tw = 240, 192
        base = self._make_grid_page(h, w)
        p1 = np.zeros((h, w), dtype=bool)
        p1[10:142, 10:230] = True
        p2 = np.zeros((h, w), dtype=bool)
        p2[158:290, 10:230] = True
        sx, sy = tw / float(w), th / float(h)
        # Top half matches pure scale; bottom panel is shifted by (+9, -5) in base coords
        base_split = base.copy()
        M_shift = np.float32([[1.0, 0.0, 9.0], [0.0, 1.0, -5.0]])
        shifted_bot = kl.cv2.warpAffine(base, M_shift, (w, h), borderMode=kl.cv2.BORDER_REPLICATE)
        base_split[150:, :] = shifted_bot[150:, :]
        top_native = kl.cv2.resize(base_split, (tw, th), interpolation=kl.cv2.INTER_AREA)

        ph, pw = 75, 60
        yy, xx = np.mgrid[:ph, :pw]
        bx = (xx + 0.5) / pw * w - 0.5
        by = (yy + 0.5) / ph * h - 0.5
        tx = np.where(by >= 150.0, (bx + 9.0) * sx, bx * sx)
        ty = np.where(by >= 150.0, (by - 5.0) * sy, by * sy)
        warp = np.stack([(tx + 0.5) / tw * 2.0 - 1.0, (ty + 0.5) / th * 2.0 - 1.0], axis=-1).astype(np.float32)
        conf = np.full((ph, pw), 0.95, dtype=np.float32)
        raw = [[], [], [], [p1, p2]]

        out_g, _ib_g, m_g = kl._apply_roma_warp_with_bounds(
            base, top_native, raw, warp, conf, warp_mode=kl.WARP_GLOBAL_H
        )
        out_p, ib_p, m_p = kl._apply_roma_warp_with_bounds(
            base, top_native, raw, warp, conf, warp_mode=kl.WARP_PANEL_AFFINE
        )
        self.assertEqual(m_g['panel_hits'], 0)
        self.assertGreaterEqual(m_p['panel_hits'], 1)
        self.assertIn('+panel', m_p['mode'])
        roi_ok = p2 & ib_p
        mae_g = float(np.mean(np.abs(base[roi_ok].astype(np.int16) - out_g[roi_ok].astype(np.int16))))
        mae_p = float(np.mean(np.abs(base[roi_ok].astype(np.int16) - out_p[roi_ok].astype(np.int16))))
        self.assertLess(mae_p, mae_g * 0.45)

    def test_tone_match_modes_color_skip_and_sfx_preservation(self):
        h, w = 220, 220
        base = np.full((h, w, 3), 250, dtype=np.uint8)
        for y in range(16, h - 16, 18):
            kl.cv2.line(base, (12, y), (w - 12, y), (18, 18, 18), 4)
        top_washed = np.clip(base.astype(np.float32) * 0.68 + 56.0, 0, 255).astype(np.uint8)
        top_washed[90:106, 90:106] = (220, 30, 30)  # colored SFX on B&W page
        ib = np.ones((h, w), dtype=bool)

        out_off, st_off = kl._apply_top_tone_match(base, top_washed, ib, kl.TONE_OFF)
        self.assertEqual(st_off, 'off')
        self.assertTrue(np.array_equal(out_off, top_washed))

        _, st_noop = kl._apply_top_tone_match(base, base.copy(), ib, kl.TONE_AUTO)
        self.assertEqual(st_noop, 'auto_noop')

        out_auto, st_auto = kl._apply_top_tone_match(base, top_washed, ib, kl.TONE_AUTO)
        self.assertEqual(st_auto, 'auto_applied')
        self.assertLess(float(out_auto[16, 40, 0]), 35.0)
        self.assertGreater(float(out_auto[5, 5, 0]), 242.0)
        self.assertTrue((out_auto[90:106, 90:106] == np.array([220, 30, 30], dtype=np.uint8)).all())

        out_gentle, st_gentle = kl._apply_top_tone_match(base, top_washed, ib, kl.TONE_GENTLE)
        out_strong, st_strong = kl._apply_top_tone_match(base, top_washed, ib, kl.TONE_STRONG)
        self.assertEqual(st_gentle, 'gentle_applied')
        self.assertEqual(st_strong, 'strong_applied')
        self.assertLessEqual(float(out_strong[16, 40, 0]), float(out_auto[16, 40, 0]))
        self.assertGreater(float(out_gentle[16, 40, 0]), float(out_strong[16, 40, 0]))

        # Full-color page must skip tone matching
        color_page = base.copy()
        color_page[:, :, 0] = np.clip(color_page[:, :, 0].astype(np.int16) - 60, 0, 255).astype(np.uint8)
        out_col, st_col = kl._apply_top_tone_match(color_page, top_washed, ib, kl.TONE_STRONG)
        self.assertEqual(st_col, 'skip_color')
        self.assertTrue(np.array_equal(out_col, top_washed))

    def test_sharpen_enhances_text_edges_without_amplifying_flat_paper_noise(self):
        rng = np.random.default_rng(7)
        img = np.full((160, 160, 3), 245, dtype=np.uint8)
        noise = rng.integers(-3, 4, size=(60, 160, 1))
        img[:60] = np.clip(img[:60].astype(np.int16) + noise, 0, 255).astype(np.uint8)
        kl.cv2.rectangle(img, (50, 95), (110, 125), (30, 30, 30), -1)
        img[75:] = kl.cv2.GaussianBlur(img[75:], (5, 5), 1.2)

        out0 = kl._apply_top_sharpen(img, kl.SHARPEN_OFF)
        out1 = kl._apply_top_sharpen(img, kl.SHARPEN_LIGHT)
        out2 = kl._apply_top_sharpen(img, kl.SHARPEN_MEDIUM)
        out3 = kl._apply_top_sharpen(img, kl.SHARPEN_STRONG)
        self.assertIs(out0, img)
        # Flat paper with mild +/-3 noise stays completely untouched in Light & Medium
        self.assertTrue(np.array_equal(out1[:55], img[:55]))
        self.assertTrue(np.array_equal(out2[:55], img[:55]))
        # Edge contrast around blurred text bar increases monotonically
        def _edge_grad(arr):
            g = kl.cv2.cvtColor(arr[85:135, 40:120], kl.cv2.COLOR_RGB2GRAY)
            return float(np.mean(np.abs(kl.cv2.Sobel(g, kl.cv2.CV_32F, 1, 0, ksize=3))))
        self.assertLess(_edge_grad(out0), _edge_grad(out1))
        self.assertLess(_edge_grad(out1), _edge_grad(out2))
        self.assertLess(_edge_grad(out2), _edge_grad(out3))

    def test_compose_mask_expand_levels_and_valid_bounds_oob_exclusion(self):
        h, w = 1600, 1600  # base_r = round(1600/430) = 4 -> Compact=2, Standard=4, Wide=6
        base = np.full((h, w, 3), 245, dtype=np.uint8)
        top = base.copy()
        kl.cv2.rectangle(base, (400, 400), (440, 480), (15, 15, 15), -1)
        kl.cv2.rectangle(top, (396, 420), (448, 460), (15, 15, 15), -1)
        # Second text change inside an arbitrary OOB zone where heuristic border scan won't trigger
        kl.cv2.rectangle(base, (900, 900), (940, 960), (15, 15, 15), -1)
        kl.cv2.rectangle(top, (900, 900), (940, 960), (180, 180, 180), -1)

        g1 = (np.ones((80, 40), dtype=bool), (400, 480, 400, 440))
        g2 = (np.ones((60, 40), dtype=bool), (900, 960, 900, 940))
        raw = [[g1, g2], [], [], []]
        translated = [[], [], [], []]
        prior = np.zeros((h, w), dtype=np.uint8)
        prior[900:960, 900:940] = 255
        valid_bounds = np.ones((h, w), dtype=bool)
        valid_bounds[880:980, 880:980] = False

        m_compact, t_compact = kl.compose(base, top, raw, translated, prior, valid_bounds=valid_bounds, mask_expand=kl.MASK_COMPACT)
        m_std, _ = kl.compose(base, top, raw, translated, prior, valid_bounds=valid_bounds, mask_expand=kl.MASK_STANDARD)
        m_wide, _ = kl.compose(base, top, raw, translated, prior, valid_bounds=valid_bounds, mask_expand=kl.MASK_WIDE)

        c_area = int(np.count_nonzero(m_compact >= 128))
        s_area = int(np.count_nonzero(m_std >= 128))
        w_area = int(np.count_nonzero(m_wide >= 128))
        self.assertGreater(c_area, 0)
        self.assertLess(c_area, s_area)
        self.assertLess(s_area, w_area)
        # OOB zone must have strictly zero mask and zero review text
        self.assertEqual(int(np.count_nonzero(m_compact[~valid_bounds])), 0)
        self.assertEqual(int(np.count_nonzero(t_compact[~valid_bounds])), 0)


@unittest.skipUnless(hasattr(kl.cv2, 'findContours'), 'requires real OpenCV')
class AlignmentAndMaskingFixesTests(unittest.TestCase):
    def _make_grid_page(self, h=280, w=220):
        img = np.full((h, w, 3), 246, dtype=np.uint8)
        for y in range(20, h - 20, 26):
            kl.cv2.line(img, (14, y), (w - 14, y), (22, 22, 22), 3)
        for x in range(20, w - 20, 26):
            kl.cv2.line(img, (x, 14), (x, h - 14), (22, 22, 22), 3)
        kl.cv2.circle(img, (w // 2, h // 2), 36, (25, 25, 25), 3)
        return img

    def _parse_logs(self, stderr_text):
        return [kl.json.loads(ln[len('@KHL_LOG '):]) for ln in stderr_text.splitlines() if ln.startswith('@KHL_LOG ')]

    def _unpack_response(self, data, w, h):
        hdr = struct.unpack('<4sIII', data[:16])
        body, s = data[16:], w * h
        top = np.frombuffer(body[:s * 3], np.uint8).reshape(h, w, 3)
        mask = np.frombuffer(body[s * 3:s * 4], np.uint8).reshape(h, w)
        text = np.frombuffer(body[s * 4:s * 5], np.uint8).reshape(h, w)
        return hdr, top, mask, text

    def test_fix1_border_replicate_no_white_bleed_and_trim_white_scan_rim(self):
        # 1A: BORDER_REPLICATE prevents bright white interpolation bleed on dark edges
        h, w = 200, 200
        dark_top = np.full((h, w, 3), 25, dtype=np.uint8)
        H = np.float64([[1.0, 0.0, 6.4], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        warped, ib = kl._warp_perspective_with_bounds(dark_top, H, w, h, kl.cv2.INTER_CUBIC)
        self.assertFalse(ib[:, :6].any())
        self.assertTrue(ib[:, 7:].all())
        # Boundary pixel right inside in_bounds must stay dark (~25), never pulled toward 255
        self.assertLess(int(warped[100, 7, 0]), 35)

        # 1B: _trim_white_scan_rim trims baked-in scanner white strips on dark base
        bg = np.full((300, 300), 40, dtype=np.uint8)
        tg = bg.copy()
        tg[:, :7] = 252  # 7px left white scan strip
        tg[:, 7] = 240   # 1px transition
        tg[-6:, :] = 250  # 6px bottom white scan strip
        ib_in = np.ones((300, 300), dtype=bool)
        ib_out, removed = kl._trim_white_scan_rim(bg, tg, ib_in)
        self.assertGreater(removed, 0)
        self.assertFalse(ib_out[150, :9].any())
        self.assertFalse(ib_out[-8:, 150].any())
        self.assertTrue(ib_out[150, 150])

        # Genuine shared white margins on both base and top must NOT be trimmed
        bg_m = np.full((300, 300), 250, dtype=np.uint8)
        bg_m[30:270, 30:270] = 45
        ib_same, removed_same = kl._trim_white_scan_rim(bg_m, bg_m.copy(), ib_in)
        self.assertEqual(removed_same, 0)
        self.assertTrue(np.array_equal(ib_same, ib_in))

        # serve() applies rim trimming in align_only mode too and logs rim_trim_px
        base_rgb = np.repeat(bg[:, :, None], 3, axis=2)
        top_rgb = np.repeat(tg[:, :, None], 3, axis=2)
        prior = np.zeros((300, 300), dtype=np.uint8)
        payload = struct.pack('<III', 300, 300, kl.FLAG_ALIGN_ONLY) + base_rgb.tobytes() + top_rgb.tobytes() + prior.tobytes()
        writer, err_buf = io.BytesIO(), io.StringIO()
        with mock.patch.object(kl, 'Detector', return_value=_FakeDetector(device='cpu')), \
             contextlib.redirect_stderr(err_buf):
            kl.serve(Path('.'), io.BytesIO(payload), writer)
        _hdr, out_top, _m, _t = self._unpack_response(writer.getvalue(), 300, 300)
        self.assertTrue((out_top[150, :7] == 40).all())
        logs = self._parse_logs(err_buf.getvalue())
        self.assertGreater(logs[-1]['rim_trim_px'], 0)
        self.assertLess(logs[-1]['in_bounds_pct'], 100.0)

    def test_fix1c_valid_bounds_skips_redundant_oob_border_clipping(self):
        h, w = 240, 220
        base = np.full((h, w, 3), 35, dtype=np.uint8)
        top = base.copy()
        # Top has a bright white strip on the right 28px (e.g. edge-bleeding white bubble)
        # while base had dark art + a JP vertical bar erased in top.
        top[:, w - 28:] = 255
        kl.cv2.rectangle(base, (w - 22, 90), (w - 10, 140), (10, 10, 10), -1)
        g = np.zeros((h, w), dtype=bool)
        g[90:140, w - 22:w - 10] = True
        raw, translated = [[g], [], [], []], [[], [], [], []]
        prior = np.zeros((h, w), dtype=np.uint8)
        # With explicit valid_bounds all-True, _detect_oob_border must NOT clip the right 28px
        mask_explicit, _ = kl.compose(base, top, raw, translated, prior, valid_bounds=np.ones((h, w), dtype=bool))
        self.assertTrue((mask_explicit[95:135, w - 20:w - 12] == 255).all())
        # With valid_bounds=None, backward-compatible _detect_oob_border still clips it
        mask_auto, _ = kl.compose(base, top, raw, translated, prior, valid_bounds=None)
        self.assertEqual(int(np.count_nonzero(mask_auto[:, w - 28:] >= 128)), 0)

    def test_fix2_native_top_prior_protocol_and_roma_warp_modes(self):
        self.assertEqual(kl.FLAG_NATIVE_TOP_PRIOR, 16)
        h, w, th, tw = 300, 240, 240, 192
        base = self._make_grid_page(h, w)
        # Homography warp of top_prior: native top is scaled (0.72, 0.70) and shifted
        M_b2t = np.float64([[0.72, 0.0, -18.0], [0.0, 0.70, 12.0], [0.0, 0.0, 1.0]])
        top_native = kl.cv2.warpPerspective(base, M_b2t, (tw, th), flags=kl.cv2.INTER_CUBIC, borderMode=kl.cv2.BORDER_REPLICATE)
        base_spot = np.zeros((h, w), dtype=np.uint8)
        base_spot[120:150, 100:140] = 255
        top_prior_h = kl.cv2.warpPerspective(base_spot, M_b2t, (tw, th), flags=kl.cv2.INTER_LINEAR, borderMode=kl.cv2.BORDER_CONSTANT, borderValue=0)
        ph, pw = 60, 48
        yy, xx = np.mgrid[:ph, :pw]
        bx, by = (xx + 0.5) / pw * w - 0.5, (yy + 0.5) / ph * h - 0.5
        tx, ty = M_b2t[0, 0] * bx + M_b2t[0, 2], M_b2t[1, 1] * by + M_b2t[1, 2]
        warp_h = np.stack([(tx + 0.5) / tw * 2.0 - 1.0, (ty + 0.5) / th * 2.0 - 1.0], axis=-1).astype(np.float32)
        conf = np.full((ph, pw), 0.95, dtype=np.float32)
        _al, ib_h, m_h, wp_h = kl._apply_roma_warp_with_bounds(
            base, top_native, [[], [], [], []], warp_h, conf, warp_mode=kl.WARP_GLOBAL_H, top_prior=top_prior_h
        )
        self.assertEqual(m_h['mode'], 'homography')
        self.assertGreater(int(wp_h[135, 120]), 220)
        self.assertEqual(int(wp_h[~ib_h].max()) if (~ib_h).any() else 0, 0)

        # Smooth nonrigid warp of top_prior
        yy_f, xx_f = np.mgrid[:h, :w].astype(np.float32)
        bend = 8.0 * np.sin(np.pi * yy_f / h)
        top_bent = kl.cv2.remap(base, xx_f - bend, yy_f, interpolation=kl.cv2.INTER_CUBIC, borderMode=kl.cv2.BORDER_REPLICATE)
        prior_bent = kl.cv2.remap(base_spot, xx_f - bend, yy_f, interpolation=kl.cv2.INTER_LINEAR, borderMode=kl.cv2.BORDER_CONSTANT, borderValue=0)
        tx_b = bx + 8.0 * np.sin(np.pi * by / h)
        warp_b = np.stack([(tx_b + 0.5) / w * 2.0 - 1.0, (by + 0.5) / h * 2.0 - 1.0], axis=-1).astype(np.float32)
        _al_b, _ib_b, m_b, wp_b = kl._apply_roma_warp_with_bounds(
            base, top_bent, [[], [], [], []], warp_b, conf, warp_mode=kl.WARP_SMOOTH_NONRIGID, top_prior=prior_bent
        )
        self.assertEqual(m_b['mode'], 'smooth_nonrigid')
        self.assertGreater(int(wp_b[135, 120]), 200)

        # Panel affine warp of top_prior
        p1, p2 = np.zeros((h, w), dtype=bool), np.zeros((h, w), dtype=bool)
        p1[10:142, 10:230] = True
        p2[158:290, 10:230] = True
        sx, sy = tw / float(w), th / float(h)
        M_sh = np.float32([[1.0, 0.0, 9.0], [0.0, 1.0, -5.0]])
        base_split = base.copy()
        base_split[150:, :] = kl.cv2.warpAffine(base, M_sh, (w, h), borderMode=kl.cv2.BORDER_REPLICATE)[150:, :]
        top_panel = kl.cv2.resize(base_split, (tw, th), interpolation=kl.cv2.INTER_AREA)
        spot_bot = np.zeros((h, w), dtype=np.uint8)
        spot_bot[205:235, 100:140] = 255
        spot_bot_sh = kl.cv2.warpAffine(spot_bot, M_sh, (w, h), flags=kl.cv2.INTER_LINEAR, borderMode=kl.cv2.BORDER_CONSTANT, borderValue=0)
        prior_panel = kl.cv2.resize(spot_bot_sh, (tw, th), interpolation=kl.cv2.INTER_LINEAR)
        tx_p = np.where(by >= 150.0, (bx + 9.0) * sx, bx * sx)
        ty_p = np.where(by >= 150.0, (by - 5.0) * sy, by * sy)
        warp_p = np.stack([(tx_p + 0.5) / tw * 2.0 - 1.0, (ty_p + 0.5) / th * 2.0 - 1.0], axis=-1).astype(np.float32)
        _al_p, _ib_p, m_p, wp_p = kl._apply_roma_warp_with_bounds(
            base, top_panel, [[], [], [], [p1, p2]], warp_p, conf, warp_mode=kl.WARP_PANEL_AFFINE, top_prior=prior_panel
        )
        self.assertGreaterEqual(m_p['panel_hits'], 1)
        self.assertGreater(int(wp_p[220, 120]), 200)

        # Wire protocol + serve() merging warped top_prior masked by in_bounds into prior
        pw_s, ph_s, tw_s, th_s = 12, 10, 6, 10
        base_s = np.full((ph_s, pw_s, 3), 50, dtype=np.uint8)
        top_s = np.full((th_s, tw_s, 3), 180, dtype=np.uint8)
        prior_s = np.zeros((ph_s, pw_s), dtype=np.uint8)
        prior_s[1:3, 1:3] = 200
        top_prior_s = np.full((th_s, tw_s), 255, dtype=np.uint8)
        flags = kl.FLAG_NATIVE_TOP | kl.FLAG_NATIVE_TOP_PRIOR
        payload = (
            struct.pack('<III', pw_s, ph_s, flags)
            + struct.pack('<II', tw_s, th_s)
            + base_s.tobytes() + top_s.tobytes() + prior_s.tobytes() + top_prior_s.tobytes()
        )
        seen = {}

        def _cap_compose(_b, _t, _r, _tr, p, valid_bounds=None, mask_expand=1, mask_coverage=0):
            seen['prior'] = p.copy()
            seen['vb'] = valid_bounds.copy()
            return np.zeros((ph_s, pw_s), dtype=np.uint8), np.zeros((ph_s, pw_s), dtype=np.uint8)

        with mock.patch.object(kl, 'Detector', return_value=_FakeDetector(device='cpu')), \
             mock.patch.object(kl, 'compose', side_effect=_cap_compose):
            kl.serve(Path('.'), io.BytesIO(payload), io.BytesIO())
        # Center-resized 6x10 sits in cols 3..9; base prior (cols 1..3) kept, warped top_prior added only inside in_bounds
        self.assertEqual(int(seen['prior'][1, 1]), 200)
        self.assertTrue((seen['prior'][:, 3:9] == 255).all())
        self.assertTrue((seen['prior'][5:, :3] == 0).all())

        # Mocked _apply_roma_warp with top_prior falls back cleanly to resized top_prior
        mock_tp = np.full((6, 4), 240, dtype=np.uint8)
        with mock.patch.object(runtime_mod, 'load_roma', return_value=_FakeRoMa()), \
             mock.patch.object(runtime_mod, '_resolve_device', return_value='cpu'), \
             mock.patch.object(align_mod, '_apply_roma_warp', side_effect=lambda b, *_a: b.copy()):
            w_out, ib_out, _m_out, wp_out = kl.refine(
                np.zeros((10, 8, 3), np.uint8), np.zeros((6, 4, 3), np.uint8), [[], [], [], []],
                Path('.'), return_bounds=True, top_prior=mock_tp,
            )
        self.assertEqual(w_out.shape, (10, 8, 3))
        self.assertEqual(ib_out.shape, (10, 8))
        self.assertEqual(wp_out.shape, (10, 8))
        self.assertTrue((wp_out == 240).all())

        # Mocked refine returning 3-tuple still handles top_prior cleanly in _align_page_top
        m_mock = {'mode': 'mock', 'p90_res': 0.0, 'grad_before': 0.0, 'grad_after': 0.0, 'panel_hits': 0, 'in_bounds_pct': 100.0}
        with mock.patch.object(kl, 'refine', return_value=(np.zeros((10, 8, 3), np.uint8), np.ones((10, 8), bool), m_mock)):
            _a, _ib, _m, _ms, wp_fb = kl._align_page_top(
                np.zeros((10, 8, 3), np.uint8), np.zeros((6, 4, 3), np.uint8), [[], [], [], []],
                Path('.'), None, dict(kl._DEFAULT_ALIGN_OPTS), True, 8, 10, top_prior=mock_tp,
            )
        self.assertEqual(wp_fb.shape, (10, 8))
        self.assertTrue((wp_fb == 240).all())

    def test_fix3_prior_dilation_wide_halo_and_white_pill_box_on_black(self):
        # Case A: white-outlined text on pitch-black bg where CTD prior only marks tight white interior
        h, w = 360, 360
        base = np.full((h, w, 3), 12, dtype=np.uint8)
        top = base.copy()
        # Base has white-filled dark-outlined text in top-left; top erases it to black
        kl.cv2.rectangle(base, (34, 34), (72, 72), (250, 250, 250), -1)
        kl.cv2.rectangle(base, (40, 40), (66, 66), (18, 18, 18), 4)
        # Wide 8px white halo around black text on dark hair (replaced by dark hair in top)
        kl.cv2.rectangle(base, (184, 34), (238, 78), (252, 252, 252), -1)
        kl.cv2.rectangle(base, (193, 43), (229, 69), (15, 15, 15), -1)
        kl.cv2.rectangle(base, (203, 50), (219, 62), (252, 252, 252), -1)
        # Rounded white author credit pill box in top over pitch-black base at bottom (<2.5% page area)
        kl.cv2.rectangle(top, (60, 240), (170, 268), (250, 250, 250), -1)
        kl.cv2.rectangle(top, (84, 246), (146, 262), (15, 15, 15), -1)
        # Add screentone strip on far right to verify zero leakage onto screentone
        base[:, 310:] = 160
        base[::2, 310::2] = 195
        top[:, 310:] = base[:, 310:]

        prior = np.zeros((h, w), dtype=np.uint8)
        prior[42:64, 42:64] = 255     # tight inner patch of white-outlined text
        prior[246:262, 84:146] = 255  # only inner black text of the white pill box
        g_halo = np.zeros((h, w), dtype=bool)
        g_halo[43:69, 193:229] = True  # tight black stroke, 9px halo extends to x=184..238

        mask, _ = kl.compose(base, top, [[g_halo], [], [], []], [[], [], [], []], prior, valid_bounds=np.ones((h, w), dtype=bool))
        # Tight white-outlined prior kept
        self.assertTrue((mask[44:62, 44:62] == 255).all())
        # Wide 7-8px white halo absorbed out to x=185..192 (beyond r+1=3px glyph dilation at x=190)
        self.assertTrue((mask[46:66, 185:192] == 255).all())
        # Rounded white pill box ends 22px away from text (x=62..84 and x=146..168) fully absorbed
        self.assertTrue((mask[244:264, 62:84] == 255).all())
        self.assertTrue((mask[244:264, 146:168] == 255).all())
        # Surrounding screentone untouched
        self.assertEqual(int(np.count_nonzero(mask[:, 310:] >= 128)), 0)

    def test_gray_room_paper_is_not_changed_ink(self):
        room = np.zeros((140, 140), bool)
        room[10:130, 10:130] = True
        glyph = np.zeros_like(room)
        glyph[48:90, 65:71] = True
        raw = [[glyph], [], [room], []]
        translated = [[], [], [room], []]
        prior = np.zeros_like(room, np.uint8)
        for gray in range(201, 220):
            for source in (gray, 252):
                base = np.full((140, 140, 3), source, np.uint8)
                top = np.full_like(base, gray)
                base[glyph] = 15
                top[65:71, 48:90] = 15
                for mode in (kl.MASK_COVERAGE_TEXT_ONLY, kl.MASK_COVERAGE_PLAIN_BUBBLE):
                    with self.subTest(gray=gray, source=source, mode=mode):
                        mask, _ = kl.compose(base, top, raw, translated, prior, mask_coverage=mode)
                        self.assertFalse(mask[20:36, 20:120].any())
                        self.assertTrue(mask[glyph].all())
                        self.assertTrue(mask[65:71, 48:90].all())

    def test_mask_coverage_text_only_vs_plain_bubble_and_faded_paper_drift(self):
        h, w = 260, 260
        base = np.full((h, w, 3), 165, dtype=np.uint8)
        top = base.copy()
        b_u8 = np.zeros((h, w), dtype=np.uint8)
        kl.cv2.ellipse(b_u8, (130, 130), (76, 86), 0, 0, 360, 1, -1)
        b_mask = b_u8 > 0
        # Faded paper drift: base=252 vs top=222 (30 levels apart)
        kl.cv2.ellipse(base, (130, 130), (76, 86), 0, 0, 360, (252, 252, 252), -1)
        kl.cv2.ellipse(top, (130, 130), (76, 86), 0, 0, 360, (222, 222, 222), -1)
        kl.cv2.ellipse(base, (130, 130), (76, 86), 0, 0, 360, (18, 18, 18), 4)
        kl.cv2.ellipse(top, (130, 130), (76, 86), 0, 0, 360, (18, 18, 18), 4)
        # JP text + rim-adjacent JP punctuation in base; CN text in top
        kl.cv2.rectangle(base, (108, 92), (124, 152), (15, 15, 15), -1)
        kl.cv2.rectangle(base, (128, 192), (138, 206), (15, 15, 15), -1)
        kl.cv2.rectangle(top, (102, 118), (158, 136), (15, 15, 15), -1)
        g = np.zeros((h, w), dtype=bool)
        g[92:152, 108:124] = True
        raw = [[g], [], [b_mask], []]
        translated = [[], [], [b_mask], []]
        prior = np.zeros((h, w), dtype=np.uint8)
        vb = np.ones((h, w), dtype=bool)

        m_text, _ = kl.compose(base, top, raw, translated, prior, valid_bounds=vb, mask_coverage=kl.MASK_COVERAGE_TEXT_ONLY)
        self.assertTrue((m_text[92:152, 108:124] == 255).all())
        self.assertTrue((m_text[118:136, 102:158] == 255).all())
        self.assertTrue((m_text[192:206, 128:138] == 255).all())
        # Blank bubble paper far from text stays 0 in TextOnly mode
        self.assertEqual(int(m_text[130, 74]), 0)
        self.assertEqual(int(m_text[130, 186]), 0)

        m_plain, _ = kl.compose(base, top, raw, translated, prior, valid_bounds=vb, mask_coverage=kl.MASK_COVERAGE_PLAIN_BUBBLE)
        self.assertTrue((m_plain[92:152, 108:124] == 255).all())
        self.assertEqual(int(m_plain[130, 74]), 255)
        self.assertEqual(int(m_plain[130, 186]), 255)
        # Outer dark border stays protected
        self.assertEqual(int(m_plain[130, 54]), 0)
        self.assertEqual(int(m_plain[130, 206]), 0)

    def test_spiky_bubble_touching_open_white_hand_never_floods_hand(self):
        h, w = 320, 320
        base = np.full((h, w, 3), 150, dtype=np.uint8)
        top = base.copy()
        # Spiky white SFX bubble (top) with wide open gap on bottom touching enclosed white hand
        for img in (base, top):
            kl.cv2.rectangle(img, (80, 40), (220, 130), (252, 252, 252), -1)
            kl.cv2.line(img, (80, 40), (220, 40), (15, 15, 15), 4)
            kl.cv2.line(img, (80, 40), (80, 130), (15, 15, 15), 4)
            kl.cv2.line(img, (220, 40), (220, 130), (15, 15, 15), 4)
            # Enclosed white hand directly connected through open gap (y=130..250)
            kl.cv2.rectangle(img, (90, 130), (210, 250), (252, 252, 252), -1)
            kl.cv2.line(img, (90, 130), (90, 250), (15, 15, 15), 4)
            kl.cv2.line(img, (210, 130), (210, 250), (15, 15, 15), 4)
            kl.cv2.line(img, (90, 250), (210, 250), (15, 15, 15), 4)
        # 2px shifted fingernail line inside hand
        kl.cv2.line(base, (120, 210), (180, 210), (20, 20, 20), 2)
        kl.cv2.line(top, (120, 212), (180, 212), (20, 20, 20), 2)
        # JP/CN SFX text inside upper bubble
        kl.cv2.rectangle(base, (125, 65), (175, 100), (15, 15, 15), -1)
        kl.cv2.rectangle(top, (115, 78), (185, 96), (15, 15, 15), -1)
        g = np.zeros((h, w), dtype=bool)
        g[65:100, 125:175] = True
        vb = np.ones((h, w), dtype=bool)
        for mc in (kl.MASK_COVERAGE_TEXT_ONLY, kl.MASK_COVERAGE_PLAIN_BUBBLE):
            mask, _ = kl.compose(
                base, top, [[g], [], [], []], [[], [], [], []],
                np.zeros((h, w), dtype=np.uint8), valid_bounds=vb, mask_coverage=mc,
            )
            self.assertTrue((mask[65:100, 125:175] == 255).all())
            self.assertEqual(int(np.count_nonzero(mask[165:245, 95:205] >= 128)), 0)

    def test_local_changed_ink_recovers_missed_strokes_and_jp_tail_without_screentone_spill(self):
        h, w = 320, 320
        base = np.full((h, w, 3), 160, dtype=np.uint8)
        base[::2, ::2] = 195  # gray screentone outside bubble
        top = base.copy()
        angles = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        radii = np.where(np.arange(24) % 2 == 0, 74.0, 58.0)
        pts = np.stack([160 + radii * np.cos(angles), 160 + radii * np.sin(angles)], axis=1).astype(np.int32)
        for img in (base, top):
            kl.cv2.fillPoly(img, [pts], (252, 252, 252))
            kl.cv2.polylines(img, [pts], True, (18, 18, 18), 4)
        # Detected JP glyph at center-top
        kl.cv2.rectangle(base, (142, 124), (176, 152), (15, 15, 15), -1)
        # Missed adjacent CN stroke in top
        kl.cv2.rectangle(top, (132, 156), (188, 168), (15, 15, 15), -1)
        # Missed JP tail 24px below seed inside bubble (within search_r=28)
        kl.cv2.rectangle(base, (148, 179), (170, 192), (15, 15, 15), -1)
        g = np.zeros((h, w), dtype=bool)
        g[124:152, 142:176] = True
        mask, _ = kl.compose(
            base, top, [[g], [], [], []], [[], [], [], []],
            np.zeros((h, w), dtype=np.uint8), valid_bounds=np.ones((h, w), dtype=bool),
        )
        self.assertGreater(kl._LAST_COMPOSE_STATS['recovered_ink_px'], 0)
        self.assertTrue((mask[156:168, 132:188] == 255).all())
        self.assertTrue((mask[179:192, 148:170] == 255).all())
        # Surrounding screentone stays 0
        self.assertEqual(int(np.count_nonzero(mask[20:70, 20:300] >= 128)), 0)
        self.assertEqual(int(np.count_nonzero(mask[250:300, 20:300] >= 128)), 0)

    def test_inverted_white_text_on_solid_black_bubble_without_leaking_to_black_hair(self):
        h, w = 320, 320
        base = np.full((h, w, 3), 240, dtype=np.uint8)
        top = base.copy()
        # External black hair at top
        base[:70, :] = 10
        top[:70, :] = 10
        # Solid black oval bubble connected by a thin black tail to external hair
        for img in (base, top):
            kl.cv2.ellipse(img, (160, 175), (52, 60), 0, 0, 360, (12, 12, 12), -1)
            kl.cv2.rectangle(img, (158, 68), (162, 120), (12, 12, 12), -1)
        # White JP text (detected), white CN text (inside), and missed adjacent white stroke (within light_r=16)
        kl.cv2.rectangle(base, (140, 142), (176, 168), (250, 250, 250), -1)
        kl.cv2.rectangle(top, (132, 174), (186, 196), (250, 250, 250), -1)
        kl.cv2.rectangle(base, (184, 148), (196, 166), (250, 250, 250), -1)
        g = np.zeros((h, w), dtype=bool)
        g[142:168, 140:176] = True
        mask, _ = kl.compose(
            base, top, [[g], [], [], []], [[], [], [], []],
            np.zeros((h, w), dtype=np.uint8), valid_bounds=np.ones((h, w), dtype=bool),
        )
        self.assertTrue((mask[142:168, 140:176] == 255).all())
        self.assertTrue((mask[174:196, 132:186] == 255).all())
        self.assertTrue((mask[148:166, 184:196] == 255).all())
        # External black hair stays 0
        self.assertEqual(int(np.count_nonzero(mask[:65, :] >= 128)), 0)

    def test_fix4b_protect_external_lineart_shields_active_glyph_interior(self):
        h, w = 200, 200
        base = np.full((h, w, 3), 245, dtype=np.uint8)
        top = base.copy()
        # Thick shared external black hair band at top connecting down into a changed glyph zone
        kl.cv2.rectangle(base, (20, 20), (180, 52), (15, 15, 15), -1)
        kl.cv2.rectangle(top, (20, 20), (180, 52), (15, 15, 15), -1)
        # Connecting dark bridge from hair down into changed glyph area
        kl.cv2.rectangle(base, (95, 50), (108, 125), (15, 15, 15), -1)
        kl.cv2.rectangle(top, (95, 50), (108, 108), (15, 15, 15), -1)
        # Distinct CN crossbar in top and JP lower tail in base inside the glyph
        kl.cv2.rectangle(top, (76, 86), (126, 102), (15, 15, 15), -1)
        kl.cv2.rectangle(base, (86, 110), (118, 126), (15, 15, 15), -1)

        g = np.zeros((h, w), dtype=bool)
        g[70:130, 74:128] = True
        mask, _ = kl.compose(base, top, [[g], [], [], []], [[], [], [], []], np.zeros((h, w), np.uint8), valid_bounds=np.ones((h, w), dtype=bool))
        # External hair outside glyph stays protected (0)
        self.assertEqual(int(mask[30, 100]), 0)
        # Shared black overlap deep inside active glyph interior (y=90..104, x=97..106) is shielded from hole carving
        self.assertTrue((mask[90:104, 97:106] == 255).all())

    def test_fix6_contrast_only_unchanged_blocks_darkened_logo_but_keeps_real_text(self):
        h, w = 220, 220
        base = np.full((h, w, 3), 250, dtype=np.uint8)
        top = base.copy()
        # Stylized unchanged logo on left: gray (165) in base, darkened to (35) in top with 1px shift
        for idx, x0 in enumerate((26, 50, 74)):
            kl.cv2.rectangle(base, (x0, 40), (x0 + 14, 95), (165, 165, 165), -1)
            kl.cv2.rectangle(base, (x0, 62 + idx * 4), (x0 + 18, 72 + idx * 4), (165, 165, 165), -1)
            kl.cv2.rectangle(top, (x0 + 1, 41), (x0 + 15, 96), (35, 35, 35), -1)
            kl.cv2.rectangle(top, (x0 + 1, 63 + idx * 4), (x0 + 19, 73 + idx * 4), (35, 35, 35), -1)
        # Real translated text on right (vertical bar -> horizontal bar)
        kl.cv2.rectangle(base, (152, 120), (164, 175), (15, 15, 15), -1)
        kl.cv2.rectangle(top, (132, 142), (186, 154), (15, 15, 15), -1)

        bg_g = kl.cv2.cvtColor(base, kl.cv2.COLOR_RGB2GRAY)
        tg_g = kl.cv2.cvtColor(top, kl.cv2.COLOR_RGB2GRAY)
        self.assertTrue(kl._is_contrast_only_unchanged((36, 102, 22, 98), bg_g, tg_g))
        self.assertFalse(kl._is_contrast_only_unchanged((116, 180, 128, 190), bg_g, tg_g))

        g_logo = np.zeros((h, w), dtype=bool)
        g_logo[36:102, 22:98] = True
        g_real = np.zeros((h, w), dtype=bool)
        g_real[116:180, 128:190] = True
        prior = np.zeros((h, w), dtype=np.uint8)
        prior[36:102, 22:98] = 255
        prior[116:180, 128:190] = 255

        mask, _ = kl.compose(base, top, [[g_logo, g_real], [], [], []], [[], [], [], []], prior, valid_bounds=np.ones((h, w), dtype=bool))
        # Darkened unchanged logo skipped completely (both RF-DETR glyph and CTD prior)
        self.assertEqual(int(np.count_nonzero(mask[36:102, 22:98] >= 128)), 0)
        # Real translated text preserved
        self.assertTrue((mask[122:172, 154:162] == 255).all())

    def test_fix7_oob_plain_bubble_cleanup_and_serve_white_paper_fill(self):
        h, w = 260, 220
        base = np.full((h, w, 3), 235, dtype=np.uint8)
        top = base.copy()
        # Bubble 1 (top-left): crosses left OOB cut (x < 40), has stray JP ink inside OOB + CN text in-bounds
        b1_u8 = np.zeros((h, w), dtype=np.uint8)
        kl.cv2.ellipse(b1_u8, (54, 72), (42, 46), 0, 0, 360, 1, -1)
        b1 = b1_u8 > 0
        # Bubble 2 (bottom-left): crosses left OOB cut (x < 40), OOB half is clean ink-free white paper
        b2_u8 = np.zeros((h, w), dtype=np.uint8)
        kl.cv2.ellipse(b2_u8, (54, 190), (42, 46), 0, 0, 360, 1, -1)
        b2 = b2_u8 > 0
        for img in (base, top):
            for cy in (72, 190):
                kl.cv2.ellipse(img, (54, cy), (42, 46), 0, 0, 360, (248, 246, 242), -1)
                kl.cv2.ellipse(img, (54, cy), (42, 46), 0, 0, 360, (18, 18, 18), 4)
        # Bubble 1 stray JP stroke in OOB (x=24..34) + changed text in-bounds (x=54..76)
        kl.cv2.rectangle(base, (24, 60), (34, 86), (15, 15, 15), -1)
        kl.cv2.rectangle(base, (56, 54), (66, 90), (15, 15, 15), -1)
        kl.cv2.rectangle(top, (50, 68), (80, 78), (15, 15, 15), -1)
        # Bubble 2 changed text ONLY in-bounds (x=54..76), OOB half clean paper
        kl.cv2.rectangle(base, (56, 172), (66, 208), (15, 15, 15), -1)
        kl.cv2.rectangle(top, (50, 186), (80, 196), (15, 15, 15), -1)

        in_bounds = np.ones((h, w), dtype=bool)
        in_bounds[:, :40] = False
        g1 = np.zeros((h, w), dtype=bool)
        g1[54:90, 56:66] = True
        g2 = np.zeros((h, w), dtype=bool)
        g2[172:208, 56:66] = True
        raw = [[g1, g2], [], [b1, b2], []]
        translated = [[], [], [b1, b2], []]
        prior = np.zeros((h, w), dtype=np.uint8)

        mask, _ = kl.compose(base, top, raw, translated, prior, valid_bounds=in_bounds, mask_coverage=kl.MASK_COVERAGE_PLAIN_BUBBLE)
        self.assertGreater(kl._LAST_COMPOSE_STATS['oob_plain_px'], 0)
        # Bubble 1 OOB stray JP ink must be covered (255), while its HD dark left outline (x=12) stays 0
        self.assertTrue((mask[60:86, 24:34] == 255).all())
        self.assertEqual(int(mask[72, 12]), 0)
        # Bubble 2 clean ink-free OOB half stays completely untouched (0)
        self.assertEqual(int(np.count_nonzero(mask[145:235, :40] >= 128)), 0)

        # TextOnly mode also covers OOB JP ink while leaving blank OOB paper (x=16..20) & Bubble 2 untouched
        mask_to, _ = kl.compose(base, top, raw, translated, prior, valid_bounds=in_bounds, mask_coverage=kl.MASK_COVERAGE_TEXT_ONLY)
        self.assertGreater(kl._LAST_COMPOSE_STATS['oob_plain_px'], 0)
        self.assertTrue((mask_to[60:86, 24:34] == 255).all())
        self.assertEqual(int(np.count_nonzero(mask_to[60:86, 16:20] >= 128)), 0)
        self.assertEqual(int(np.count_nonzero(mask_to[145:235, :40] >= 128)), 0)

        # End-to-end serve() fills Bubble 1 OOB masked pixels with base white paper, preserving outline & logs
        class _Det:
            device = 'cpu'
            def __init__(self):
                self._n = 0
            def move_to(self, _t):
                pass
            def detect(self, _rgb):
                self._n += 1
                return raw if self._n == 1 else translated

        metrics = {'mode': 'homography', 'p90_res': 0.0, 'grad_before': 0.8, 'grad_after': 0.95, 'panel_hits': 0, 'in_bounds_pct': 81.82}
        payload = struct.pack('<III', w, h, kl.FLAG_ROMA) + base.tobytes() + top.tobytes() + prior.tobytes()
        writer, err_buf = io.BytesIO(), io.StringIO()
        with mock.patch.object(kl, 'Detector', return_value=_Det()), \
             mock.patch.object(kl, 'refine', return_value=(top.copy(), in_bounds.copy(), dict(metrics))), \
             contextlib.redirect_stderr(err_buf):
            kl.serve(Path('.'), io.BytesIO(payload), writer)
        _hdr, out_top, out_mask, _out_text = self._unpack_response(writer.getvalue(), w, h)
        # Stray JP ink in Bubble 1 OOB is overwritten with sampled warm-white paper (~248, 246, 242)
        self.assertTrue((out_mask[60:86, 24:34] == 255).all())
        self.assertTrue((out_top[60:86, 24:34, 0] >= 240).all())
        # HD dark bubble outline on left (x=12) stays crisp dark (18) from base
        self.assertLess(int(out_top[72, 12, 0]), 30)
        logs = self._parse_logs(err_buf.getvalue())
        self.assertEqual(logs[-1]['event'], 'page_done')
        for key in ('rim_trim_px', 'recovered_ink_px', 'oob_plain_px', 'mask_coverage'):
            self.assertIsInstance(logs[-1][key], int)
        self.assertGreater(logs[-1]['oob_plain_px'], 0)


class LayoutBoundaryFixTests(unittest.TestCase):
    def test_trim_white_scan_side_updates_moderate_ratio_and_clears_residual_slit(self):
        h, w = 100, 60
        ib = np.ones((h, w), dtype=bool)
        bg = np.full((h, w), 80, dtype=np.uint8)
        tg = np.full((h, w), 80, dtype=np.uint8)
        # First 2 cols are solid white scan border (>= 0.65)
        tg[:, :2] = 245
        # Cols 2..4 have ~45% white rows (0.38 <= r < 0.58) so trim_d must advance to 5
        tg[:45, 2:5] = 245
        # On rows 10..29, a 3px connected residual white seam extends past eff_d=7 (cols 7..9)
        tg[10:30, 7:10] = 235
        # On rows 40..50, an interior white blob NOT connected to the trimmed edge stays intact
        tg[40:50, 12:15] = 245
        removed = kl._trim_white_scan_side(ib, bg, tg, 20)
        self.assertGreater(removed, h * 7)
        self.assertFalse(ib[:, :7].any())
        self.assertFalse(ib[10:30, 7:10].any())
        self.assertTrue(ib[10:30, 10].all())
        self.assertTrue(ib[40:50, 12:15].all())

    def test_collect_changed_prior_rescues_small_changed_cluster_attached_to_large_title(self):
        h, w = 220, 260
        base = np.full((h, w), 245, dtype=np.uint8)
        top = np.full((h, w), 245, dtype=np.uint8)
        # Large unchanged title area (prior covers 180x80 = 14400 px)
        prior = np.zeros((h, w), dtype=np.uint8)
        prior[20:140, 20:200] = 255
        # Small genuinely changed cluster (14x14=196 < 21600*0.012=259.2, >= 48) triggers rescue path
        strong = np.zeros((h, w), dtype=bool)
        strong[120:134, 176:190] = True
        base[120:134, 176:190] = 245
        top[120:134, 176:190] = 20
        # Unchanged dark title strokes in the upper part (no strong diff)
        base[30:60, 40:160] = 40
        top[30:60, 40:160] = 40
        active_bubble = np.zeros((h, w), dtype=bool)
        active_rooms = set()
        _pad, rec = kl._collect_changed_prior(prior, [], active_bubble, strong, base, top, active_rooms, 2)
        # Rescued changed cluster is kept
        self.assertTrue(rec[120:134, 176:190].all())
        # Upper unchanged title stays excluded
        self.assertFalse(rec[30:60, 40:160].any())

    def test_absorb_white_halo_rim_absorbs_connected_dark_outline_only(self):
        h, w = 80, 120
        base = np.full((h, w), 240, dtype=np.uint8)
        top = np.full((h, w), 240, dtype=np.uint8)
        cover = np.zeros((h, w), dtype=bool)
        cover[30:44, 30:50] = True
        plain = np.zeros((h, w), dtype=bool)
        valid = np.ones((h, w), dtype=bool)
        # Connected new dark outline right below cover (t3 < 105, b3 - t3 > 45, diff > 35)
        top[44:48, 32:48] = 20
        # Disconnected dark mark nearby -> must NOT be absorbed
        top[46:50, 70:85] = 20
        # Unchanged dark line touching cover -> diff == 0, must NOT be absorbed
        base[26:30, 32:48] = 20
        top[26:30, 32:48] = 20
        diff = np.abs(base.astype(np.int16) - top.astype(np.int16)).astype(np.uint8)
        out = kl._absorb_white_halo_rim(cover, plain, base, top, valid, diff, halo_r=6, box_r=12)
        self.assertTrue(out[44:47, 34:46].all())
        self.assertFalse(out[46:50, 70:85].any())
        self.assertFalse(out[26:30, 32:48].any())

    def test_text_only_ignores_shifted_bubble_outline_crescent(self):
        h, w = 220, 220
        base = np.full((h, w, 3), 210, dtype=np.uint8)
        top = base.copy()
        b_u8 = np.zeros((h, w), dtype=np.uint8)
        kl.cv2.ellipse(b_u8, (110, 110), (60, 50), 0, 0, 360, 1, -1)
        b_mask = b_u8 > 0
        # Top has white bubble with black outline at (60, 50); base outline is shifted 2px inward at (58, 48).
        kl.cv2.ellipse(base, (110, 110), (60, 50), 0, 0, 360, (250, 250, 250), -1)
        kl.cv2.ellipse(base, (110, 110), (58, 48), 0, 0, 360, (15, 15, 15), 1)
        kl.cv2.ellipse(top, (110, 110), (60, 50), 0, 0, 360, (250, 250, 250), -1)
        kl.cv2.ellipse(top, (110, 110), (60, 50), 0, 0, 360, (15, 15, 15), 1)
        # Real changed text inside bubble center.
        kl.cv2.rectangle(base, (104, 88), (116, 132), (15, 15, 15), -1)
        kl.cv2.rectangle(top, (88, 104), (132, 116), (15, 15, 15), -1)
        g = np.zeros((h, w), dtype=bool)
        g[88:132, 104:116] = True
        mask, _ = kl.compose(
            base, top, [[g], [], [b_mask], []], [[], [], [b_mask], []],
            np.zeros((h, w), dtype=np.uint8), valid_bounds=np.ones((h, w), dtype=bool),
            mask_coverage=kl.MASK_COVERAGE_TEXT_ONLY,
        )
        self.assertTrue((mask[92:128, 106:114] == 255).all())
        # Shifted inner outline rim crescent at (110, 52) stays strictly 0.
        self.assertEqual(int(mask[110, 52]), 0)

    def test_oob_plain_bubble_does_not_leak_onto_top_screentone(self):
        h, w = 220, 220
        base = np.full((h, w, 3), 240, dtype=np.uint8)
        # Gray halftone screentone band across the top OOB region.
        yy, xx = np.indices((h, w))
        tone = np.where((yy + xx) % 2 == 0, 110, 175).astype(np.uint8)
        base[:70, :, :] = tone[:70, :, None]
        top = base.copy()
        b_u8 = np.zeros((h, w), dtype=np.uint8)
        kl.cv2.ellipse(b_u8, (110, 48), (60, 44), 0, 0, 360, 1, -1)
        b_mask = b_u8 > 0
        for img in (base, top):
            kl.cv2.ellipse(img, (110, 48), (60, 44), 0, 0, 360, (250, 250, 250), -1)
            kl.cv2.ellipse(img, (110, 48), (60, 44), 0, 0, 360, (15, 15, 15), 3)
        # Changed text strictly inside the in-bounds bubble region.
        kl.cv2.rectangle(base, (104, 34), (116, 70), (15, 15, 15), -1)
        kl.cv2.rectangle(top, (90, 46), (130, 58), (15, 15, 15), -1)
        g = np.zeros((h, w), dtype=bool)
        g[34:70, 104:116] = True
        in_bounds = np.ones((h, w), dtype=bool)
        in_bounds[:14, :] = False
        mask, _ = kl.compose(
            base, top, [[g], [], [b_mask], []], [[], [], [b_mask], []],
            np.zeros((h, w), dtype=np.uint8), valid_bounds=in_bounds,
            mask_coverage=kl.MASK_COVERAGE_TEXT_ONLY,
        )
        self.assertEqual(kl._LAST_COMPOSE_STATS['oob_plain_px'], 0)
        self.assertEqual(int(np.count_nonzero(mask[:14, :70] >= 128)), 0)
        self.assertEqual(int(np.count_nonzero(mask[:14, 150:] >= 128)), 0)

    def test_text_only_keeps_faded_gray_bubble_text_and_thin_white_on_black_stroke(self):
        # (a) Standalone faded gray text (135 on 250 paper) inside active plain bubble is preserved in TextOnly mode.
        h, w = 220, 220
        base = np.full((h, w, 3), 250, dtype=np.uint8)
        top = base.copy()
        b_u8 = np.zeros((h, w), dtype=np.uint8)
        kl.cv2.ellipse(b_u8, (110, 110), (74, 56), 0, 0, 360, 1, -1)
        b_mask = b_u8 > 0
        for img in (base, top):
            kl.cv2.ellipse(img, (110, 110), (74, 56), 0, 0, 360, (15, 15, 15), 3)
        # Strong dark text on left activates the bubble.
        kl.cv2.rectangle(base, (66, 86), (78, 132), (15, 15, 15), -1)
        kl.cv2.rectangle(top, (56, 102), (88, 114), (15, 15, 15), -1)
        # Standalone faded gray text (135) on right has zero strong_ink pixels.
        kl.cv2.rectangle(base, (124, 92), (144, 128), (135, 135, 135), -1)
        bg_g = kl.cv2.cvtColor(base, kl.cv2.COLOR_RGB2GRAY)
        tg_g = kl.cv2.cvtColor(top, kl.cv2.COLOR_RGB2GRAY)
        _, strong_a = kl._strong_ink_mask(bg_g, tg_g)
        self.assertFalse(strong_a[92:128, 124:144].any())
        g_left = np.zeros((h, w), dtype=bool)
        g_left[86:132, 66:78] = True
        mask_a, _ = kl.compose(
            base, top, [[g_left], [], [b_mask], []], [[], [], [b_mask], []],
            np.zeros((h, w), dtype=np.uint8), valid_bounds=np.ones((h, w), dtype=bool),
            mask_coverage=kl.MASK_COVERAGE_TEXT_ONLY,
        )
        self.assertTrue((mask_a[96:124, 128:140] == 255).all())

        # (b) 2px-thin white stroke (248) on solid black (12) produces strong == True and is preserved.
        base_b = np.full((120, 120, 3), 12, dtype=np.uint8)
        top_b = base_b.copy()
        base_b[40:80, 59:61, :] = 248
        bg_b = kl.cv2.cvtColor(base_b, kl.cv2.COLOR_RGB2GRAY)
        tg_b = kl.cv2.cvtColor(top_b, kl.cv2.COLOR_RGB2GRAY)
        _, strong_b = kl._strong_ink_mask(bg_b, tg_b)
        self.assertTrue(strong_b[44:76, 59:61].all())
        g_b = np.zeros((120, 120), dtype=bool)
        g_b[36:84, 54:66] = True
        mask_b, _ = kl.compose(
            base_b, top_b, [[g_b], [], [], []], [[], [], [], []],
            np.zeros((120, 120), dtype=np.uint8), valid_bounds=np.ones((120, 120), dtype=bool),
        )
        self.assertTrue((mask_b[44:76, 59:61] == 255).all())

    def test_white_bubble_never_jumps_light_changed_into_adjacent_dark_hair(self):
        h, w = 120, 160
        base = np.full((h, w), 248, dtype=np.uint8)
        top = base.copy()
        # Pitch-black hair block sitting 10px to the right of the white bubble seed.
        base[20:100, 74:140] = 12
        top[20:100, 74:140] = 12
        # 3px-shifted bright highlight inside the dark hair.
        base[45:65, 90:100] = 240
        top[45:65, 93:103] = 240
        non_plain_cover = np.zeros((h, w), dtype=bool)
        non_plain_cover[40:70, 34:64] = True
        plain_cover = np.zeros((h, w), dtype=bool)
        valid_top = np.ones((h, w), dtype=bool)
        unchanged_wall = kl._compute_unchanged_wall(base, top)
        out, _added = kl._trace_local_changed_ink(
            non_plain_cover, plain_cover, base, top, valid_top, unchanged_wall, r=3,
        )
        self.assertEqual(int(np.count_nonzero(out[45:65, 90:103])), 0)

    def test_isolated_mode_import_and_check_deps(self):
        import subprocess
        script_path = _SCRIPTS_DIR / 'koharu_layout.py'
        res_deps = subprocess.run(
            [sys.executable, '-I', '-u', str(script_path), '--check-deps'],
            capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(res_deps.returncode, 0, msg=res_deps.stderr)
        self.assertIn('OK', res_deps.stdout)
        code = (
            "import importlib.util; "
            f"spec = importlib.util.spec_from_file_location('koharu_layout', r'{script_path}'); "
            "mod = importlib.util.module_from_spec(spec); "
            "spec.loader.exec_module(mod); "
            "assert mod.MASK_COVERAGE_TEXT_ONLY == 0 and callable(mod.compose)"
        )
        res_imp = subprocess.run(
            [sys.executable, '-I', '-c', code],
            capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(res_imp.returncode, 0, msg=res_imp.stderr)

    def test_select_connected_and_ink_evidence_invariants(self):
        from layout import geometry as geom_mod, mask as mask_mod
        m = np.zeros((5, 5), dtype=bool)
        m[1, 1] = True
        m[2, 2] = True  # diagonal neighbor of (1, 1)
        m[4, 4] = True  # disconnected
        seed = np.zeros((5, 5), dtype=bool)
        seed[1, 1] = True
        c4 = geom_mod.select_connected(m, seed, connectivity=4)
        c8 = geom_mod.select_connected(m, seed, connectivity=8)
        self.assertTrue(c4[1, 1] and not c4[2, 2] and not c4[4, 4])
        self.assertTrue(c8[1, 1] and c8[2, 2] and not c8[4, 4])
        self.assertFalse(geom_mod.select_connected(m, np.zeros_like(seed)).any())
        self.assertFalse(geom_mod.select_connected(np.zeros_like(m), np.ones_like(seed)).any())
        arr = np.arange(25, dtype=np.uint8).reshape(5, 5)
        np.testing.assert_array_equal(geom_mod.roi_sub(arr, (1, 4, 2, 5)), arr[1:4, 2:5])
        base = np.full((32, 32), 240, dtype=np.uint8)
        top = base.copy()
        base[10:18, 12:18] = 20
        valid = np.ones((32, 32), dtype=bool)
        ev = mask_mod.build_ink_evidence(base, top, valid)
        diff, strong = mask_mod._strong_ink_mask(base, top)
        np.testing.assert_array_equal(ev.diff, diff)
        np.testing.assert_array_equal(ev.strong, strong & valid)
        np.testing.assert_array_equal(ev.unchanged_wall, mask_mod._compute_unchanged_wall(base, top))
        self.assertEqual(mask_mod.MASK_THRESH['dark_ink'], 110)
        self.assertEqual(mask_mod.MASK_THRESH['strong_diff'], 95)

    def test_darkened_halftone_unchanged_sfx_is_not_masked(self):
        h, w = 220, 220
        yy, xx = np.indices((h, w))
        # Crisp 2px halftone checkerboard in base vs darkened/crushed halftone in top
        base_tone = np.where(((yy // 2) + (xx // 2)) % 2 == 0, 235, 18).astype(np.uint8)
        top_tone = np.where(((yy // 2) + (xx // 2)) % 2 == 0, 62, 22).astype(np.uint8)
        base = np.repeat(base_tone[:, :, None], 3, axis=2)
        top = np.repeat(top_tone[:, :, None], 3, axis=2)
        # Identical white-outlined SFX on left (unchanged)
        for img in (base, top):
            kl.cv2.line(img, (48, 52), (48, 152), (250, 250, 250), 14)
            kl.cv2.line(img, (48, 96), (86, 96), (250, 250, 250), 14)
            kl.cv2.line(img, (48, 52), (48, 152), (14, 14, 14), 6)
            kl.cv2.line(img, (48, 96), (86, 96), (14, 14, 14), 6)
        # Genuine translated text on right (changed on the same darkened screentone)
        kl.cv2.rectangle(base, (148, 55), (162, 145), (250, 250, 250), -1)
        kl.cv2.rectangle(base, (152, 60), (158, 140), (14, 14, 14), -1)
        kl.cv2.rectangle(top, (130, 88), (186, 110), (250, 250, 250), -1)
        kl.cv2.rectangle(top, (135, 93), (181, 105), (14, 14, 14), -1)

        prior = np.zeros((h, w), dtype=np.uint8)
        prior[40:164, 34:100] = 255
        prior[50:150, 126:190] = 255
        mask, _ = kl.compose(
            base, top, [[], [], [], []], [[], [], [], []], prior,
            valid_bounds=np.ones((h, w), dtype=bool),
        )
        self.assertEqual(int(np.count_nonzero(mask[40:164, 34:100] >= 128)), 0)
        self.assertGreater(int(np.count_nonzero(mask[88:110, 130:186] >= 128)), 400)

    def test_prior_straddling_oob_edge_clips_before_contrast_check(self):
        h, w = 220, 220
        yy, xx = np.indices((h, w))
        base = np.full((h, w, 3), 252, dtype=np.uint8)
        dots = np.where((yy % 4 < 2) & (xx % 4 < 2), 235, 18).astype(np.uint8)
        dots_dark = np.where((yy % 4 < 2) & (xx % 4 < 2), 75, 18).astype(np.uint8)
        # Large dotted SFX straddling OOB boundary at x=50
        base[50:170, 20:100] = dots[50:170, 20:100, None]
        top = np.full((h, w, 3), 255, dtype=np.uint8)
        top[50:170, 50:100] = dots_dark[50:170, 50:100, None]
        # Genuine changed text elsewhere so compose runs normal active-cover branch
        kl.cv2.rectangle(base, (150, 70), (164, 150), (14, 14, 14), -1)
        kl.cv2.rectangle(top, (134, 102), (186, 118), (14, 14, 14), -1)
        valid_bounds = np.ones((h, w), dtype=bool)
        valid_bounds[:, :50] = False
        prior = np.zeros((h, w), dtype=np.uint8)
        prior[46:174, 18:104] = 255
        prior[66:154, 130:190] = 255
        mask, _ = kl.compose(
            base, top, [[], [], [], []], [[], [], [], []], prior,
            valid_bounds=valid_bounds,
        )
        self.assertEqual(int(np.count_nonzero(mask[:, :115] >= 128)), 0)
        self.assertGreater(int(np.count_nonzero(mask[95:125, 130:190] >= 128)), 300)

    def test_text_only_plain_bubble_skips_faint_vignette_and_1px_shifted_icon(self):
        h, w = 260, 220
        base = np.full((h, w, 3), 254, dtype=np.uint8)
        top = np.full((h, w, 3), 254, dtype=np.uint8)
        b_mask = np.zeros((h, w), dtype=bool)
        b_mask[16:244, 16:204] = True
        for img in (base, top):
            kl.cv2.rectangle(img, (16, 16), (204, 244), (15, 15, 15), 3)
        # Blown-out soft light-gray airbrush stipple vignette around the top/left interior
        rng = np.random.default_rng(7)
        stipple = rng.integers(196, 255, size=(42, 160), dtype=np.uint8)
        base[24:66, 28:188, :] = stipple[:, :, None]
        # Unchanged black outline icon shifted by 1px inside the same room
        kl.cv2.circle(base, (58, 130), 16, (15, 15, 15), 3)
        kl.cv2.circle(top, (59, 130), 16, (15, 15, 15), 3)
        # Genuine changed text in center
        kl.cv2.rectangle(base, (108, 92), (120, 168), (15, 15, 15), -1)
        kl.cv2.rectangle(top, (96, 118), (144, 134), (15, 15, 15), -1)
        g = np.zeros((h, w), dtype=bool)
        g[90:170, 104:124] = True
        mask, _ = kl.compose(
            base, top, [[g], [], [b_mask], []], [[], [], [b_mask], []],
            np.zeros((h, w), dtype=np.uint8), valid_bounds=np.ones((h, w), dtype=bool),
            mask_coverage=kl.MASK_COVERAGE_TEXT_ONLY,
        )
        self.assertEqual(int(np.count_nonzero(mask[24:66, 28:188] >= 128)), 0)
        self.assertEqual(int(np.count_nonzero(mask[110:150, 38:78] >= 128)), 0)
        self.assertTrue((mask[120:132, 98:142] == 255).all())

    def test_erased_halftone_sfx_on_white_paper_and_tiny_bubble_punctuation_preserved(self):
        # (a) Halftone-filled SFX erased to solid white paper must NOT be treated as contrast-only unchanged
        h, w = 160, 160
        yy, xx = np.indices((h, w))
        base = np.full((h, w, 3), 252, dtype=np.uint8)
        top = base.copy()
        dots = np.where(((yy // 2) + (xx // 2)) % 2 == 0, 235, 18).astype(np.uint8)
        base[40:120, 48:112] = dots[40:120, 48:112, None]
        bg = kl.cv2.cvtColor(base, kl.cv2.COLOR_RGB2GRAY)
        tg = kl.cv2.cvtColor(top, kl.cv2.COLOR_RGB2GRAY)
        self.assertFalse(kl._is_contrast_only_unchanged((44, 116, 52, 108), bg, tg))

        # (b) Tiny 2x2 changed punctuation mark (sc=3..4, high seed ratio) inside plain bubble is preserved
        b_mask = np.zeros((h, w), dtype=bool)
        b_mask[12:148, 12:148] = True
        b2 = np.full((h, w, 3), 252, dtype=np.uint8)
        t2 = b2.copy()
        for img in (b2, t2):
            kl.cv2.rectangle(img, (12, 12), (148, 148), (15, 15, 15), 3)
        kl.cv2.rectangle(b2, (60, 40), (70, 100), (15, 15, 15), -1)
        kl.cv2.rectangle(t2, (48, 62), (82, 74), (15, 15, 15), -1)
        # Tiny 2x2 dark punctuation dot (only 3 strong pixels) removed in top
        b2[112:114, 96:98] = 15
        b2[112, 96] = 252  # 3 dark pixels total (< 4)
        g = np.zeros((h, w), dtype=bool)
        g[40:100, 60:70] = True
        mask, _ = kl.compose(
            b2, t2, [[g], [], [b_mask], []], [[], [], [b_mask], []],
            np.zeros((h, w), dtype=np.uint8), valid_bounds=np.ones((h, w), dtype=bool),
            mask_coverage=kl.MASK_COVERAGE_TEXT_ONLY,
        )
        self.assertEqual(int(mask[113, 97]), 255)


if __name__ == '__main__':
    unittest.main()
