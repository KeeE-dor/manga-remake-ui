from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
from pathlib import Path
from struct import pack
import time

import numpy as np
import pytest
from PIL import Image

from manga_remake import export
from manga_remake.application import rename_top
from manga_remake.application.rename_top import RenameRollbackError, apply_renames, plan_renames
from manga_remake.application.workflow import Pair
from manga_remake.domain.config import OutputConfig
from manga_remake.domain.types import MatchSource, MatchStatus, PageLayers, PageRef, PairDecision
from manga_remake.storage import files


def _load_boot_module():
    boot_path = Path(__file__).resolve().parents[1] / "packaging" / "boot.py"
    spec = importlib.util.spec_from_file_location("manga_remake_packaging_boot", boot_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_mrp_bytes(header: bytes, mask_png: bytes, top_png: bytes, review_png: bytes = b"") -> bytes:
    chunks = (header, mask_png, review_png, top_png)
    return b"MRP1" + b"".join(pack("<I", len(c)) + c for c in chunks)


def _make_pair(root: Path, raw_name: str, top_name: str) -> Pair:
    raw_path = root / "base" / raw_name
    top_path = root / "top" / top_name
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    top_path.parent.mkdir(parents=True, exist_ok=True)
    if not raw_path.exists():
        raw_path.write_bytes(raw_name.encode("utf-8"))
    if not top_path.exists():
        top_path.write_bytes(top_name.encode("utf-8"))
    raw = PageRef("raw", raw_path.name, raw_path.stem, files.digest(raw_path), path=raw_path)
    top = PageRef("top", top_path.name, top_path.stem, files.digest(top_path), path=top_path)
    return Pair(raw, top, PairDecision(raw.page_id, top.page_id, MatchSource.BY_ORDER, MatchStatus.CONFIRMED))


def test_atomic_retries_nt_permission_error_and_never_retries_file_exists(tmp_path, monkeypatch):
    monkeypatch.setattr(files.os, "name", "nt")
    sleeps: list[float] = []
    monkeypatch.setattr(time, "sleep", sleeps.append)

    target = tmp_path / "out.bin"
    orig_rename = Path.rename
    rename_calls = 0

    def flaky_rename(self: Path, dst: Path) -> Path:
        nonlocal rename_calls
        rename_calls += 1
        if rename_calls < 3:
            err = PermissionError(13, "sharing violation")
            err.winerror = 32
            raise err
        return orig_rename(self, dst)

    monkeypatch.setattr(Path, "rename", flaky_rename)
    files.atomic(target, b"hello")
    assert target.read_bytes() == b"hello"
    assert rename_calls == 3
    assert sleeps == [0.02, 0.04]

    # FileExistsError must not be retried
    sleeps.clear()
    exists_calls = 0

    def fail_exists(self: Path, dst: Path) -> Path:
        nonlocal exists_calls
        exists_calls += 1
        raise FileExistsError("already exists")

    monkeypatch.setattr(Path, "rename", fail_exists)
    with pytest.raises(FileExistsError):
        files.atomic(tmp_path / "other.bin", b"world")
    assert exists_calls == 1
    assert sleeps == []

    # os.replace path with previous digest also retries WinError 32
    sleeps.clear()
    prev = files.digest(target)
    orig_replace = files.os.replace
    replace_calls = 0

    def flaky_replace(src, dst):
        nonlocal replace_calls
        replace_calls += 1
        if replace_calls < 2:
            err = PermissionError(13, "locked")
            err.winerror = 32
            raise err
        return orig_replace(src, dst)

    monkeypatch.setattr(files.os, "replace", flaky_replace)
    files.atomic(target, b"updated", previous=prev)
    assert target.read_bytes() == b"updated"
    assert replace_calls == 2
    assert sleeps == [0.02]


def test_open_project_rejects_malformed_headers_and_invalid_dimensions_before_load_rgb(tmp_path, monkeypatch):
    raw_file = tmp_path / "raw.png"
    Image.new("RGB", (8, 6), (10, 20, 30)).save(raw_file)
    raw_digest = files.digest(raw_file)
    mask_png = files.image_bytes(np.full((6, 8), 255, dtype=np.uint8), compress_level=1)
    top_png = files.image_bytes(np.full((6, 8, 3), 100, dtype=np.uint8), compress_level=1)

    mrp = tmp_path / "bad.mrp"

    # Bad UTF-8 header
    mrp.write_bytes(_make_mrp_bytes(b"\xff\xfe\xfd", mask_png, top_png))
    with pytest.raises(ValueError, match="Invalid MRP header encoding"):
        files.open_project(mrp)

    # Unsupported version=2
    hdr = f"version=2\nraw_path={raw_file}\nraw_region=full\nraw_sha256={raw_digest}\nwidth=8\nheight=6\n".encode()
    mrp.write_bytes(_make_mrp_bytes(hdr, mask_png, top_png))
    with pytest.raises(ValueError, match="Unsupported MRP version: 2"):
        files.open_project(mrp)

    # Empty raw_path
    hdr = f"version=1\nraw_path=\nraw_region=full\nraw_sha256={raw_digest}\nwidth=8\nheight=6\n".encode()
    mrp.write_bytes(_make_mrp_bytes(hdr, mask_png, top_png))
    with pytest.raises(ValueError, match="Missing MRP raw_path"):
        files.open_project(mrp)

    # UNC raw_path (backslash and forward-slash)
    for unc in (r"\\server\share\raw.png", "//server/share/raw.png"):
        hdr = f"version=1\nraw_path={unc}\nraw_region=full\nwidth=8\nheight=6\n".encode()
        mrp.write_bytes(_make_mrp_bytes(hdr, mask_png, top_png))
        with pytest.raises(ValueError, match="Unsafe UNC raw_path"):
            files.open_project(mrp)

    # Traversal relative raw_path
    hdr = b"version=1\nraw_path=../escape.png\nraw_region=full\nwidth=8\nheight=6\n"
    mrp.write_bytes(_make_mrp_bytes(hdr, mask_png, top_png))
    with pytest.raises(ValueError, match="Unsafe relative raw_path"):
        files.open_project(mrp)

    # Invalid dimensions must fail BEFORE calling load_rgb
    monkeypatch.setattr(files, "load_rgb", lambda *_a, **_kw: pytest.fail("load_rgb must not be called"))
    for w, h in (("0", "6"), ("-4", "6"), ("8", "0"), ("bad", "6"), ("8", "bad")):
        hdr = (
            f"version=1\nraw_path={raw_file}\nraw_region=full\n"
            f"raw_sha256={raw_digest}\nwidth={w}\nheight={h}\n"
        ).encode()
        mrp.write_bytes(_make_mrp_bytes(hdr, mask_png, top_png))
        with pytest.raises(ValueError, match="Invalid MRP dimensions"):
            files.open_project(mrp)


def test_export_guards_none_inputs_and_psd_v1_limits(monkeypatch):
    base = np.zeros((4, 4, 3), dtype=np.uint8)
    top = np.ones((4, 4, 3), dtype=np.uint8)
    mask = np.full((4, 4), 255, dtype=np.uint8)
    no_flat = PageLayers(base, top, mask, None, None)

    with pytest.raises(ValueError, match="Flattened image is required for PSD export"):
        export.psd(no_flat)

    with pytest.raises(ValueError, match="Flattened image is required for layered export"):
        export.layered(no_flat, OutputConfig())

    with pytest.raises(ValueError, match="Image array is required for encoding"):
        export.encode(None, "png", OutputConfig())

    with pytest.raises(ValueError, match="PSD layer ASCII name exceeds 255 bytes"):
        export._record(4, 4, b"a" * 256, "层", 255, [])

    valid = PageLayers(base, top, mask, None, top)
    monkeypatch.setattr(export, "_PSD_MAX_BYTES", 100)
    with pytest.raises(ValueError, match="PSD output exceeds version 1 2 GiB limit"):
        export.psd(valid)


def test_rename_top_retry_journal_and_rollback_error(tmp_path, monkeypatch):
    # 1. Transient PermissionError (WinError 32) retried in _move and journal removed on success
    monkeypatch.setattr(rename_top.os, "name", "nt")
    sleeps: list[float] = []
    monkeypatch.setattr(time, "sleep", sleeps.append)

    pair = _make_pair(tmp_path / "retry_case", "001.png", "top_a.jpg")
    plan = plan_renames([pair])
    journal_path = pair.top.path.parent / ".manga-remake-rename-journal.json"

    orig_rename = Path.rename
    rename_calls = 0
    seen_journal = None

    def flaky_rename(self: Path, dst: Path) -> Path:
        nonlocal rename_calls, seen_journal
        rename_calls += 1
        if seen_journal is None and journal_path.is_file():
            seen_journal = json.loads(journal_path.read_text(encoding="utf-8"))
        if rename_calls == 1:
            err = PermissionError(13, "sharing violation")
            err.winerror = 32
            raise err
        return orig_rename(self, dst)

    monkeypatch.setattr(Path, "rename", flaky_rename)
    apply_renames(plan)

    assert not journal_path.exists()
    assert sleeps == [0.02]
    assert seen_journal is not None and seen_journal["version"] == 1
    assert len(seen_journal["entries"]) == 1
    entry = seen_journal["entries"][0]
    assert entry["source"] == str(pair.top.path)
    assert entry["target"] == str(pair.top.path.with_name("001.jpg"))
    assert Path(entry["temp"]).parent == pair.top.path.parent

    # 2. Clean rollback deletes journal and raises OSError
    monkeypatch.setattr(Path, "rename", orig_rename)
    clean_root = tmp_path / "clean_rollback"
    p_a = _make_pair(clean_root, "a.png", "b.jpg")
    p_b = _make_pair(clean_root, "b.png", "a.jpg")
    clean_plan = plan_renames([p_a, p_b])
    clean_journal = p_a.top.path.parent / ".manga-remake-rename-journal.json"

    orig_move = rename_top._move
    move_calls = 0

    def fail_second_move(src: Path, dst: Path) -> None:
        nonlocal move_calls
        move_calls += 1
        assert clean_journal.is_file()
        if move_calls == 2:
            raise OSError("disk full")
        orig_move(src, dst)

    monkeypatch.setattr(rename_top, "_move", fail_second_move)
    with pytest.raises(OSError, match="已还原"):
        apply_renames(clean_plan)
    assert not clean_journal.exists()

    # 3. Rollback failure retains journal and raises RenameRollbackError
    fail_root = tmp_path / "failed_rollback"
    f_a = _make_pair(fail_root, "a.png", "b.jpg")
    f_b = _make_pair(fail_root, "b.png", "a.jpg")
    fail_plan = plan_renames([f_a, f_b])
    fail_journal = f_a.top.path.parent / ".manga-remake-rename-journal.json"

    call_idx = 0

    def fail_move_and_rollback(src: Path, dst: Path) -> None:
        nonlocal call_idx
        call_idx += 1
        if call_idx == 2:
            raise OSError("stage failed")
        if call_idx == 3:
            raise OSError("rollback blocked")
        orig_move(src, dst)

    monkeypatch.setattr(rename_top, "_move", fail_move_and_rollback)
    with pytest.raises(RenameRollbackError) as exc_info:
        apply_renames(fail_plan)

    err = exc_info.value
    assert err.needs_invalidate is True
    assert len(err.failures) == 1
    assert "rollback blocked" in err.failures[0]
    assert fail_journal.is_file()


def test_boot_rotating_log_sink_concurrent_writes_and_gui_detection(tmp_path, monkeypatch):
    boot = _load_boot_module()

    # _is_gui_command detection
    assert boot._is_gui_command(["boot.py"]) is True
    assert boot._is_gui_command(["boot.py", "gui"]) is True
    assert boot._is_gui_command(["boot.py", "--models", "m", "gui"]) is True
    assert boot._is_gui_command(["boot.py", "--models=m", "gui"]) is True
    assert boot._is_gui_command(["boot.py", "render"]) is False
    assert boot._is_gui_command(["boot.py", "--models", "gui", "render"]) is False
    assert boot._is_gui_command(["boot.py", "doctor", "--models", "m"]) is False
    assert boot._is_gui_command(["boot.py", "match", "--raw", "gui"]) is False

    # RotatingLogSink multi-threaded write + rotation without corruption
    monkeypatch.setattr(boot, "MAX_LOG_BYTES", 512)
    monkeypatch.setattr(boot, "MAX_ROTATED", 50)
    sink = boot.RotatingLogSink(tmp_path / "logs", level="info")

    def worker(tid: int) -> None:
        for i in range(15):
            payload = json.dumps({"level": "info", "event": "tick", "tid": tid, "seq": i})
            sink.write(f"@INFER_LOG {payload}\n")
        sink.flush()

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(worker, range(6)))
    sink.close()

    log_files = sorted((tmp_path / "logs").glob("events.jsonl*"))
    assert len(log_files) >= 2
    parsed_events = []
    for lf in log_files:
        for raw_line in lf.read_text(encoding="utf-8").splitlines():
            parsed_events.append(json.loads(raw_line))
    assert len(parsed_events) == 90
    assert {(e["tid"], e["seq"]) for e in parsed_events} == {
        (t, s) for t in range(6) for s in range(15)
    }
