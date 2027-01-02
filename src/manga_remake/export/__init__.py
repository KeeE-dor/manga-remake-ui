"""RGB image, review PSD and editable directory encoders."""
from io import BytesIO
from struct import pack, unpack_from

import numpy as np
from PIL import Image, TiffImagePlugin

from ..storage.files import encode_pool, image_bytes, json_bytes, opaque_mask

_PSD_MAX_BYTES = 2 * 1024**3 - 1


def _block(data):
    return pack(">I", len(data)) + data


def _parse_tiff_strips(raw: bytes, h: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    if len(raw) < 8 or raw[:2] not in (b"II", b"MM"):
        raise ValueError("Invalid TIFF header")
    endian = "<" if raw[:2] == b"II" else ">"
    magic, ifd_offset = unpack_from(f"{endian}HI", raw, 2)
    if magic != 42:
        raise ValueError(f"Unsupported TIFF magic: {magic}")
    (num_entries,) = unpack_from(f"{endian}H", raw, ifd_offset)
    offsets = counts = None
    for idx in range(num_entries):
        entry = ifd_offset + 2 + idx * 12
        tag, field_type, count = unpack_from(f"{endian}HHI", raw, entry)
        if tag not in (273, 279):
            continue
        if field_type == 3:
            fmt, width = "H", 2
        elif field_type == 4:
            fmt, width = "I", 4
        else:
            raise ValueError(f"Unsupported TIFF tag {tag} type {field_type}")
        src = entry + 8 if count * width <= 4 else unpack_from(f"{endian}I", raw, entry + 8)[0]
        values = unpack_from(f"{endian}{count}{fmt}", raw, src)
        if tag == 273:
            offsets = values
        else:
            counts = values
    if offsets is None or counts is None or len(offsets) != h or len(counts) != h:
        raise ValueError("Missing or mismatched TIFF strip metadata")
    return offsets, counts


def _packbits_plane(plane: np.ndarray) -> tuple[bytes, bytes]:
    arr = np.ascontiguousarray(plane)
    h = arr.shape[0]
    buf = BytesIO()
    info = TiffImagePlugin.ImageFileDirectory_v2()
    info[278] = 1
    Image.fromarray(arr, "L").save(buf, format="TIFF", compression="packbits", tiffinfo=info)
    raw = buf.getvalue()
    offsets, counts = _parse_tiff_strips(raw, h)
    if all(offsets[i] + counts[i] == offsets[i + 1] for i in range(h - 1)):
        rle_data = raw[offsets[0] : offsets[-1] + counts[-1]]
    else:
        rle_data = b"".join(raw[o : o + c] for o, c in zip(offsets, counts))
    return pack(f">{h}H", *counts), rle_data


def _intern_plane(unique_planes: list[np.ndarray], plane: np.ndarray) -> int:
    h, w = plane.shape[:2]
    for idx, existing in enumerate(unique_planes):
        if plane is existing or (
            plane[0, 0] == existing[0, 0]
            and plane[-1, -1] == existing[-1, -1]
            and plane[h // 2, w // 2] == existing[h // 2, w // 2]
            and np.array_equal(plane, existing)
        ):
            return idx
    unique_planes.append(plane)
    return len(unique_planes) - 1


def _record(w, h, ascii_name, name, opacity, planes):
    if len(ascii_name) > 255:
        raise ValueError("PSD layer ASCII name exceeds 255 bytes")
    ids = (0, 1, 2, -2)[:len(planes)]
    rect = pack(">4i", 0, 0, h, w)
    channels = b"".join(
        pack(">hI", i, 2 + len(lengths) + len(data))
        for i, (lengths, data) in zip(ids, planes)
    )
    pascal = bytes([len(ascii_name)]) + ascii_name
    pascal += bytes(-len(pascal) % 4)
    mask = rect + bytes([255, 0, 0, 0]) if -2 in ids else b""
    unicode_name = pack(">I", len(name)) + name.encode("utf-16be")
    extra = _block(mask) + _block(b"") + pascal + b"8BIMluni" + _block(unicode_name)
    return (rect + pack(">H", len(ids)) + channels + b"8BIMnorm"
            + bytes([opacity, 0, 0, 0]) + _block(extra))


def psd(layers):
    if layers.flattened is None:
        raise ValueError("Flattened image is required for PSD export")
    h, w = layers.base.shape[:2]
    if not (0 < max(h, w) <= 30000):
        raise ValueError("PSD dimensions exceed version 1 limits")
    unique_planes: list[np.ndarray] = []
    base_ids = [_intern_plane(unique_planes, layers.base[..., i]) for i in range(3)]
    top_ids = [_intern_plane(unique_planes, layers.top[..., i]) for i in range(3)]
    flat_ids = [_intern_plane(unique_planes, layers.flattened[..., i]) for i in range(3)]
    mask_id = _intern_plane(unique_planes, opaque_mask(layers))

    encoded = list(encode_pool().map(_packbits_plane, unique_planes))
    mask_plane = encoded[mask_id]
    rows = [
        (b"OriginalHD", "高清原图", 255, [encoded[i] for i in base_ids]),
        (b"OverlayMask", "汉化覆盖蒙版", 0, [mask_plane] * 4),
        (b"TranslatedOverlay", "汉化覆盖层", 255, [encoded[i] for i in top_ids] + [mask_plane]),
    ]
    comp_planes = [encoded[i] for i in flat_ids]

    records = b"".join(_record(w, h, *row) for row in rows)
    info_len = 2 + len(records) + sum(
        2 + len(lengths) + len(data)
        for _, _, _, planes in rows
        for lengths, data in planes
    )
    info_pad = info_len % 2
    layer_info_len = info_len + info_pad
    total_bytes = (
        48
        + layer_info_len
        + sum(len(lengths) + len(data) for lengths, data in comp_planes)
    )
    if layer_info_len > _PSD_MAX_BYTES or (4 + layer_info_len + 4) > 0xFFFFFFFF or total_bytes > _PSD_MAX_BYTES:
        raise ValueError("PSD output exceeds version 1 2 GiB limit")

    out = bytearray()
    out += pack(">4sH6xHIIHH", b"8BPS", 1, 3, h, w, 8, 3)
    out += bytes(8)
    out += pack(">IIh", 4 + layer_info_len + 4, layer_info_len, 3)
    out += records
    for _, _, _, planes in rows:
        for lengths, data in planes:
            out += b"\x00\x01"
            out += lengths
            out += data
    if info_pad:
        out += b"\x00"
    out += bytes(4)
    out += b"\x00\x01"
    for lengths, _ in comp_planes:
        out += lengths
    for _, data in comp_planes:
        out += data
    return bytes(out)


def _jpeg(array, output):
    return image_bytes(array, "JPEG", quality=output.jpeg_quality, subsampling=0)


ENCODERS = {
    "png": lambda array, output: image_bytes(array, compress_level=output.png_compress_level),
    "jpg": _jpeg,
    "jpeg": _jpeg,
    "webp": lambda array, output: image_bytes(array, "WEBP", lossless=True),
}


def encode(array, fmt, output):
    if array is None:
        raise ValueError("Image array is required for encoding")
    if fmt not in ENCODERS:
        raise ValueError(f"Unsupported output {fmt}")
    return ENCODERS[fmt](array, output)


def layered(layers, output):
    if layers.flattened is None:
        raise ValueError("Flattened image is required for layered export")

    def _iter():
        parts = {"base.png": layers.base, "top.png": layers.top, "preview.png": layers.flattened}
        if layers.mask is not None:
            parts["mask.png"] = layers.mask
        yield from encode_pool().map(lambda item: (item[0], encode(item[1], "png", output)), parts.items())
        yield "manifest.json", json_bytes(dict(version=1, files=list(parts), width=layers.base.shape[1],
                                             height=layers.base.shape[0], exporter_id=output.exporter_id))

    return _iter()
