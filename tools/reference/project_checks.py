"""Independent readback with the frozen manga-core project and PSD readers."""
from pathlib import Path
import subprocess
import numpy as np
from PIL import Image

from manga_remake.domain.types import PageLayers, PageRef
from manga_remake.engines.blend import blend_soft_alpha
from manga_remake.export import psd
from manga_remake.storage.files import digest, open_project, project_bytes


def check(probe, directory):
    raw = directory / "原图=01.png"
    base = np.full((15, 21, 3), (210, 70, 130), np.uint8)
    Image.fromarray(base).save(raw)
    page = PageRef("raw", raw.name, raw.stem, digest(raw), path=raw)
    mask = np.resize(np.array([0, 1, 127, 128, 254, 255], np.uint8), base.shape[:2])
    top = 255 - base
    layers = PageLayers(base, top, mask, mask, blend_soft_alpha(base, top, mask), edit_version=1)
    (directory/"python.mrp").write_bytes(project_bytes(layers, page))
    (directory/"layers.psd").write_bytes(psd(layers))
    subprocess.run([str(probe), str(directory)], timeout=60, check=True)
    meta, decoded = open_project(directory/"rust.mrp")
    if decoded.review_text is not None or not decoded.edit_version or meta["raw_path"] != str(raw):
        raise ValueError("Rust MRP metadata mismatch")
    for key in ("base", "top", "mask", "flattened"):
        np.testing.assert_array_equal(getattr(layers, key), getattr(decoded, key))
    return dict(mrp_both_directions=True, psd_channels=True, exit_code=0)
