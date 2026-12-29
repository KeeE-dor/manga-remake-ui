"""Regression tests for the reference gates and shared CTD path."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from tools import verify
from tools.reference import khl_capture as kh
from tools.reference.comparator import compare_against_frozen_baseline
from manga_remake.inference.preprocess import preprocess_ctd_1024_rgb


def test_crossings_include_secondary_edges_and_rust_margin():
    check = kh._count_threshold_and_review_crossings
    assert check(np.array([[.9, .865]]), [[.9, .875]], .75) == (0, 1)
    assert check(np.array([[.9, .751]]), [[.9, .749]], .75) == (1, 0)
    with pytest.raises(ValueError):
        check(np.array([[.9]]), [[.9, .749]], .75)


def test_no_implicit_identity_without_reference(tmp_path):
    broken = tmp_path / "baseline.json"
    broken.write_text("{")
    missing = verify._load_baseline_pair_fingerprints(broken)
    assert verify._locate_required_pair([Path("005.jpg")], [Path("005.jpg")], "005", missing) is None


@pytest.mark.parametrize("field,value", [("per_page", []), ("mode", "PlainBubble"), ("in_bounds_pct", 0)])
def test_report_evidence(field, value):
    path = verify.PROJECT_ROOT / "docs/migration/baseline.json"
    ref = json.loads(path.read_text(encoding="utf8"))
    current = json.loads(path.read_text(encoding="utf8"))
    real = current["real_dual_mode"]
    row = real["python_vs_rust_ctd"] if field == "per_page" else real["suite2_text_rows"][0]
    row[field] = value
    assert not compare_against_frozen_baseline(ref, current)["passed"]


def test_ctd_shared_filtered_input():
    rgb = np.random.default_rng(42).integers(256, size=(2048, 1025, 3), dtype=np.uint8)
    buf, meta = preprocess_ctd_1024_rgb(rgb)
    assert meta == [(2048, 1025, 1024, 513)]
    expected = Image.fromarray(rgb).resize((513, 1024), Image.Resampling.BILINEAR)
    assert np.array_equal(np.rint(buf[0, :, :, :513].transpose(1, 2, 0)*255), np.asarray(expected))


def test_switching_services_rebinds_global_device(monkeypatch):
    from manga_remake.layout import align, runtime
    states = runtime.LayoutRuntimeState(), runtime.LayoutRuntimeState()
    devices = []
    monkeypatch.setattr(runtime, "_set_roma_device", devices.append)
    model = SimpleNamespace(to=lambda dev: None, match=lambda a,b: devices[-1])
    img = np.zeros((3,3,3))
    for i, dev in [(0,"cpu"), (1,"mps"), (0,"cpu")]:
        _, used = align._invoke_roma_on_device(model,img,img,Path("."),dev,runtime_state=states[i])
        assert used == dev
