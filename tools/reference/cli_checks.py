"""Synthetic CLI acceptance from an empty working directory."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from PIL import Image, ImageDraw

from manga_remake.storage.files import open_project
from tools.reference.project_checks import check


def fixture(run):
    raw, top = run / "base", run / "translation"
    image = Image.new("RGB", (384, 512), "white")
    pen = ImageDraw.Draw(image)
    for y in range(30, 480, 35):
        pen.rectangle((y//5, y, 365, y+17), outline="black", width=2)
    pen.ellipse((60, 50, 260, 230), fill="white", outline="black", width=3)
    for directory, message in ((raw, "123"), (top, "ABC")):
        directory.mkdir()
        pen.rectangle((100, 100, 200, 160), fill="white")
        pen.text((120, 120), message, fill="black", font_size=24)
        image.save(directory/"001.png")
    return raw, top


def cli(directory, models, *args):
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[2]/"src"),
               MANGA_MODELS_DIR=str(models), PYTHONUTF8="1")
    env.pop("MANGA_RS_ROOT", None)
    result = subprocess.run([sys.executable, "-m", "manga_remake", *map(str, args),
                             "--settings", "clean.json"], cwd=directory, env=env, capture_output=True,
                            encoding="utf8", errors="replace", timeout=240)
    if result.returncode:
        raise RuntimeError((args[0], result.returncode, result.stdout[-650:], result.stderr[-700:]))
    data = json.loads(result.stdout)
    if not data["ok"]:
        raise ValueError(args[0])
    return data


def integration(run, models):
    clean = run/"clean"
    clean.mkdir()
    raw, top = fixture(run)
    plan = run/"remake"/"match_state.json"
    calls = []
    def call(*args):
        start = time.monotonic()
        data = cli(clean, models, *args)
        calls.append(dict(command=args[0], elapsed_s=round(time.monotonic()-start,3), exit_code=0))
        return data
    call("doctor")
    call("match", "--raw", raw, "--top", top, "--strategy", "name", "--plan", plan)
    for mode in ("text", "bubble"):
        render = ("render", "--plan", plan, "--mode", mode, "--out", run/mode)
        if call(*render, "--dry-run")["counts"] != {"ready": 1}:
            raise ValueError("Bad dry run")
        row = call(*render)["rows"][0]
        image, project = map(Path, row["targets"][:2])
        call("inspect-project", project)
        with Image.open(image) as img:
            np.testing.assert_array_equal(np.asarray(img), open_project(project)[1].flattened)
        (run/f"{mode}.json").write_text(json.dumps(row["stages"]), encoding="utf8")
        if call(*render)["counts"] != {"reused": 1}:
            raise ValueError("Bad checkpoint")
    call("verify")
    return dict(calls=calls, pixel_roundtrips=2, exit_code=0)


def verify_storage(run, root, models):
    compat = run/"compat"
    compat.mkdir()
    probe = Path(os.environ.get("MANGA_PROJECT_PROBE", root/".local"/"p67-temp"/"project_probe.exe"))
    return dict(compatibility=check(probe, compat), cli=integration(run, models))
