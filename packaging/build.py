"""Assemble and audit a reproducible Windows x64 portable Manga Remake 2.0 package."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from importlib.metadata import distributions
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import sysconfig
import zipfile

ROOT = Path(__file__).resolve().parents[1]
_PKG_DIR = Path(__file__).resolve().parent
if str(_PKG_DIR) not in sys.path:
    sys.path.insert(0, str(_PKG_DIR))

from audit import audit_release_dir, sha256_file  # noqa: E402

IGNORE = shutil.ignore_patterns(
    "__pycache__",
    "*.pyc",
    "*.pyo",
    "*.whl",
    "*.log",
    "*.jsonl",
    "direct_url.json",
    ".git",
    "*.pdb",
    "Scripts",
    "PORTABLE_MANIFEST.json",
    "*.mrp",
    "*.psd",
    "*.bat",
)
OVERLAY_PATTERNS = (
    ("PyQt6", ("PyQt6", "pyqt6-*.dist-info", "pyqt6_qt6-*.dist-info", "pyqt6_sip-*.dist-info")),
    ("onnxruntime", ("onnxruntime", "onnxruntime_gpu-*.dist-info", "onnxruntime-*.dist-info")),
)


def _copy_tree_filtered(src: Path, dst: Path) -> None:
    if sys.platform == "win32":
        robocopy = shutil.which("robocopy")
        if robocopy:
            dst.mkdir(parents=True, exist_ok=True)
            cmd = [
                robocopy, str(src), str(dst), "/E", "/MT:16", "/NFL", "/NDL", "/NJH", "/NJS", "/NP",
                "/XD", "__pycache__", ".git", "Scripts",
                "/XF", "*.pyc", "*.pyo", "*.whl", "*.log", "*.jsonl", "direct_url.json",
                "*.pdb", "PORTABLE_MANIFEST.json", "*.mrp", "*.psd", "*.bat",
            ]
            proc = subprocess.run(cmd, capture_output=True)
            if proc.returncode >= 8:
                raise OSError(f"robocopy failed ({proc.returncode}): {src} -> {dst}")
            return
    shutil.copytree(src, dst, ignore=IGNORE)


def _write_checksums(dest: Path) -> tuple[str, int]:
    files = [p for p in sorted(dest.rglob("*")) if p.is_file() and p != dest / "SHA256SUMS.txt"]
    with ThreadPoolExecutor(max_workers=8) as pool:
        hashes = list(pool.map(sha256_file, files))
    rows = [f"{digest}  {path.relative_to(dest).as_posix()}" for path, digest in zip(files, hashes)]
    manifest = dest / "SHA256SUMS.txt"
    manifest.write_text("\n".join(rows) + "\n", encoding="utf-8", newline="\n")
    return sha256_file(manifest), len(rows)


def _overlay_missing_packages(site: Path) -> None:
    source = Path(sysconfig.get_path("purelib"))
    for sentinel, patterns in OVERLAY_PATTERNS:
        if (site / sentinel).is_dir():
            continue
        copied = False
        for pattern in patterns:
            matches = list(source.glob(pattern))
            if not matches:
                continue
            if len(matches) != 1:
                raise ValueError(f"Ambiguous package overlay for {pattern}: {matches}")
            shutil.copytree(matches[0], site / matches[0].name, ignore=IGNORE)
            copied = True
        if not copied or not (site / sentinel).is_dir():
            raise ValueError(f"Required package {sentinel} missing in runtime and host purelib")


def _resolve_lock_path(backend: str, *, for_write: bool = False) -> Path:
    specific = ROOT / "packaging" / f"runtime-lock.{backend}.json"
    default = ROOT / "packaging" / "runtime-lock.json"
    if for_write:
        return default if backend == "cu130" else specific
    if specific.is_file():
        return specific
    return default


def _validate_and_write_lock(
    dest: Path, site: Path, *, backend: str = "cu130", update_lock: bool
) -> tuple[dict[str, str], str]:
    packages = {d.metadata["Name"]: d.version for d in distributions(path=[str(site)]) if d.metadata["Name"]}
    cv = [k for k in packages if k.lower().startswith("opencv")]
    if len(cv) != 1 or not packages[cv[0]].startswith("4."):
        raise ValueError(f"Require exactly one OpenCV 4.x distribution, found {cv}")
    lock_text = json.dumps(packages, sort_keys=True, indent=2) + "\n"
    pin = _resolve_lock_path(backend, for_write=update_lock)
    if pin.is_file() and not update_lock:
        if json.loads(pin.read_text(encoding="utf-8")) != packages:
            raise ValueError(f"Installed runtime packages differ from {pin.relative_to(ROOT).as_posix()}")
    elif update_lock:
        pin.write_text(lock_text, encoding="utf-8", newline="\n")
    dest_lock = dest / "runtime-lock.json"
    dest_lock.write_text(lock_text, encoding="utf-8", newline="\n")
    return packages, sha256_file(dest_lock)


def _ship_weights(dest: Path, models_dir: Path) -> list[dict[str, object]]:
    manifest = dest / "src" / "manga_remake" / "inference" / "models_manifest.json"
    shipped = []
    for name, entry in sorted(json.loads(manifest.read_text(encoding="utf-8"))["models"].items()):
        if Path(name).name != name:
            raise ValueError(f"Invalid manifest model name: {name}")
        src = models_dir / name
        if not src.is_file():
            raise FileNotFoundError(f"Missing model weight: {src}")
        copy = dest / "models" / name
        shutil.copyfile(src, copy)
        actual_sha = sha256_file(copy)
        if actual_sha != str(entry["sha256"]).lower() or copy.stat().st_size != int(entry["size"]):
            raise ValueError(f"Model verification failed for {name}")
        shipped.append({"name": name, "size": int(entry["size"]), "sha256": actual_sha})
    return shipped


def _read_app_version() -> str:
    init_text = (ROOT / "src" / "manga_remake" / "__init__.py").read_text(encoding="utf-8")
    match = re.search(r'^__version__\s*=\s*["\']([^"\']+)["\']', init_text, re.MULTILINE)
    if not match:
        raise ValueError("Unable to parse __version__ from src/manga_remake/__init__.py")
    return match.group(1)


def _read_git_commit() -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short=12", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return "unknown"
    commit = proc.stdout.strip()
    return commit if proc.returncode == 0 and commit else "unknown"


def _compile_launcher(dest: Path) -> None:
    import os
    import time

    compiler = Path(os.environ["SystemRoot"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    icon = ROOT / "src/manga_remake/assets/app-icon.ico"
    out_exe = dest / "MangaRemake.exe"
    cmd = [
        str(compiler), "/nologo", "/target:winexe", "/platform:x64",
        "/reference:System.Windows.Forms.dll", "/optimize+", f"/win32icon:{icon}",
        f"/out:{out_exe}", str(_PKG_DIR / "launcher.cs"),
    ]
    tmp_dir = dest.parent / f".csc_tmp_{dest.name}"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, TEMP=str(tmp_dir), TMP=str(tmp_dir))
    try:
        for attempt in range(3):
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
            if proc.returncode == 0 and out_exe.is_file():
                return
            if attempt < 2:
                time.sleep(0.5 * (attempt + 1))
                out_exe.unlink(missing_ok=True)
        raise RuntimeError(f"csc.exe failed ({proc.returncode}): {(proc.stdout + proc.stderr).strip()}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _copy_top_level_files(dest: Path) -> None:
    _compile_launcher(dest)
    for rel in ("LICENSE", "THIRD_PARTY_NOTICES.md"):
        src = ROOT / rel
        if not src.is_file():
            raise FileNotFoundError(f"Missing required notice file: {src}")
        shutil.copyfile(src, dest / src.name)
    readme_src = ROOT / "packaging" / "README.txt"
    if not readme_src.is_file():
        raise FileNotFoundError(f"Missing required portable guide: {readme_src}")
    shutil.copyfile(readme_src, dest / "README.txt")
    shutil.copyfile(ROOT / "packaging" / "boot.py", dest / "boot.py")
    for cmd_name in ("start.cmd", "start-debug.cmd", "create-shortcut.cmd"):
        cmd_text = (ROOT / "packaging" / cmd_name).read_text(encoding="utf-8")
        (dest / cmd_name).write_bytes(cmd_text.replace("\r\n", "\n").replace("\n", "\r\n").encode("utf-8"))


def _find_7z_and_sfx() -> tuple[Path, Path | None]:
    found = shutil.which("7z")
    seven_zip = Path(found) if found else Path(r"C:\Program Files\7-Zip\7z.exe")
    shim = seven_zip.with_suffix(".shim")
    if shim.is_file():
        for line in shim.read_text(encoding="utf-8", errors="ignore").splitlines():
            key, sep, value = line.partition("=")
            if sep and key.strip().lower() == "path":
                target = Path(value.strip().strip('"').strip("'"))
                if target.is_file():
                    seven_zip = target
                break
    sfx_candidates = (
        seven_zip.with_name("7z.sfx"),
        Path(r"C:\Program Files\7-Zip\7z.sfx"),
        Path.home() / "scoop" / "apps" / "7zip" / "current" / "7z.sfx",
    )
    sfx_module = next((candidate for candidate in sfx_candidates if candidate.is_file()), None)
    return seven_zip, sfx_module


def wrap_7z_as_sfx(archive_7z: Path, out_exe: Path | None = None) -> Path:
    if not archive_7z.is_file():
        raise FileNotFoundError(f"7z archive not found: {archive_7z}")
    _, sfx_module = _find_7z_and_sfx()
    if sfx_module is None or not sfx_module.is_file():
        raise FileNotFoundError("7z.sfx GUI self-extractor module not found")
    exe = out_exe or archive_7z.with_suffix(".exe")
    exe.parent.mkdir(parents=True, exist_ok=True)
    chunk_size = 4 * 1024 * 1024
    with exe.open("wb") as out_fh:
        for src_path in (sfx_module, archive_7z):
            with src_path.open("rb") as src_fh:
                while chunk := src_fh.read(chunk_size):
                    out_fh.write(chunk)
    sha_path = exe.with_name(f"{exe.name}.sha256")
    sha_path.write_text(f"{sha256_file(exe)}  {exe.name}\n", encoding="utf-8", newline="\n")
    return exe


def _make_archive(dest: Path, kind: str) -> Path:
    if kind == "zip":
        archive = dest.parent / f"{dest.name}.zip"
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for item in sorted(dest.rglob("*")):
                if item.is_file():
                    zf.write(item, f"{dest.name}/{item.relative_to(dest).as_posix()}")
        return archive
    seven_zip, sfx_module = _find_7z_and_sfx()
    if not seven_zip.is_file():
        raise FileNotFoundError(f"7z.exe not found: {seven_zip}")
    if kind == "sfx":
        if sfx_module is None or not sfx_module.is_file():
            raise FileNotFoundError("7z.sfx GUI self-extractor module not found")
        archive = dest.parent / f"{dest.name}.exe"
        subprocess.run([str(seven_zip), "a", "-t7z", f"-sfx{sfx_module}", str(archive), str(dest)], check=True)
        return archive
    if kind == "7z":
        archive = dest.parent / f"{dest.name}.7z"
        subprocess.run([str(seven_zip), "a", "-t7z", str(archive), str(dest)], check=True)
        return archive
    raise ValueError(f"Unsupported archive format: {kind}")


def assemble(
    dest: Path,
    runtime_dir: Path,
    models_dir: Path | None = None,
    *,
    backend: str = "cu130",
    update_lock: bool = False,
    archive: str = "none",
    verify_sums: bool = True,
) -> dict[str, object]:
    """Assemble and self-audit a standalone Windows x64 portable directory."""
    if sys.version_info[:2] != (3, 12) or not (runtime_dir / "python312.dll").is_file():
        raise ValueError("Expected Windows CPython 3.12 x64 runtime directory")
    dest.mkdir(parents=True, exist_ok=False)
    runtime_dest = dest / "python"
    _copy_tree_filtered(runtime_dir, runtime_dest)
    site = runtime_dest / "Lib" / "site-packages"
    _overlay_missing_packages(site)
    packages, lock_sha = _validate_and_write_lock(dest, site, backend=backend, update_lock=update_lock)
    _copy_tree_filtered(ROOT / "src" / "manga_remake", dest / "src" / "manga_remake")
    for folder in ("models", "config", "logs"):
        (dest / folder).mkdir()
    shipped_models = _ship_weights(dest, models_dir) if models_dir else []
    _copy_top_level_files(dest)
    app_version = _read_app_version()
    git_commit = _read_git_commit()
    pkg_manifest = {
        "schema_version": 1,
        "product": "Manga Remake 2.0",
        "version": app_version,
        "git_commit": git_commit,
        "platform": "win-x64",
        "python_version": "3.12",
        "backend": backend,
        "models_included": bool(models_dir),
        "models": shipped_models,
        "package_count": len(packages),
        "runtime_lock_sha256": lock_sha,
        "built_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    (dest / "PACKAGE_MANIFEST.json").write_text(
        json.dumps(pkg_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    sums_sha, indexed_files = _write_checksums(dest)
    audit = audit_release_dir(
        dest,
        expect_models=bool(models_dir),
        runtime_lock_path=_resolve_lock_path(backend),
        verify_sums=verify_sums,
    )
    if not audit["passed"]:
        raise RuntimeError(f"Release audit failed: {audit['issues']}")
    archive_path = _make_archive(dest, archive) if archive != "none" else None
    archive_sha: str | None = None
    if archive_path is not None:
        archive_sha = sha256_file(archive_path)
        sha_path = archive_path.with_name(f"{archive_path.name}.sha256")
        sha_path.write_text(f"{archive_sha}  {archive_path.name}\n", encoding="utf-8", newline="\n")
    return {
        "dest": str(dest),
        "version": app_version,
        "git_commit": git_commit,
        "backend": backend,
        "models_included": bool(models_dir),
        "packages": len(packages),
        "indexed_files": indexed_files,
        "total_bytes": audit["total_bytes"],
        "sha256sums_sha256": sums_sha,
        "runtime_lock_sha256": lock_sha,
        "archive": str(archive_path) if archive_path else None,
        "archive_sha256": archive_sha,
        "audit": audit,
    }


def main(argv: list[str] | None = None) -> int:
    cli = argparse.ArgumentParser(description="Build a standalone Windows x64 portable Manga Remake 2.0 package.")
    cli.add_argument("--dest", type=Path, default=None)
    cli.add_argument("--runtime", type=Path, default=None)
    cli.add_argument("--models", type=Path, default=None)
    cli.add_argument("--backend", default="cu130", choices=("cu130", "cu128", "cu126", "cpu"))
    cli.add_argument("--archive", default="none", choices=("none", "zip", "7z", "sfx"))
    cli.add_argument("--wrap-sfx", type=Path, default=None)
    cli.add_argument("--update-lock", action="store_true")
    args = cli.parse_args(argv)
    if args.wrap_sfx is not None:
        exe = wrap_7z_as_sfx(args.wrap_sfx.resolve())
        print(
            json.dumps(
                {"archive": str(exe), "archive_sha256": sha256_file(exe), "bytes": exe.stat().st_size},
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    if args.dest is None or args.runtime is None:
        cli.error("--dest and --runtime are required unless --wrap-sfx is provided")
    summary = assemble(
        args.dest.resolve(),
        args.runtime.resolve(),
        args.models.resolve() if args.models else None,
        backend=args.backend,
        update_lock=args.update_lock,
        archive=args.archive,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
