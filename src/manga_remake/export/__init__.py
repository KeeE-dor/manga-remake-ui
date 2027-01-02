"""RGB image, review PSD and editable directory encoders."""
from struct import pack

from ..storage.files import encode_pool, image_bytes, json_bytes, opaque_mask


def _block(data):
    return pack(">I", len(data)) + data


def _record(w, h, ascii_name, name, opacity, planes):
    ids = (0, 1, 2, -2)[:len(planes)]
    rect = pack(">4i", 0, 0, h, w)
    channels = b"".join(pack(">hI", i, w*h+2) for i in ids)
    pascal = bytes([len(ascii_name)]) + ascii_name
    pascal += bytes(-len(pascal) % 4)
    mask = rect + bytes([255, 0, 0, 0]) if -2 in ids else b""
    unicode_name = pack(">I", len(name)) + name.encode("utf-16be")
    extra = _block(mask) + _block(b"") + pascal + b"8BIMluni" + _block(unicode_name)
    return (rect + pack(">H", len(ids)) + channels + b"8BIMnorm"
            + bytes([opacity, 0, 0, 0]) + _block(extra))


def psd(layers):
    h, w = layers.base.shape[:2]
    if not (0 < max(h, w) <= 30000):
        raise ValueError("PSD dimensions exceed version 1 limits")
    mask = opaque_mask(layers).tobytes()
    rgb = lambda a: [a[..., i].tobytes() for i in range(3)]
    rows = [(b"OriginalHD", "高清原图", 255, rgb(layers.base)),
            (b"OverlayMask", "汉化覆盖蒙版", 0, [mask]*4),
            (b"TranslatedOverlay", "汉化覆盖层", 255, rgb(layers.top)+[mask])]
    records = b"".join(_record(w, h, *row) for row in rows)
    channels = b"".join(b"\0\0"+p for row in rows for p in row[-1])
    info = pack(">h", 3) + records + channels
    header = pack(">4sH6xHIIHH", b"8BPS", 1, 3, h, w, 8, 3)
    sections = _block(_block(info + bytes(len(info) % 2)) + _block(b""))
    return header + bytes(8) + sections + bytes(2) + b"".join(rgb(layers.flattened))


def _jpeg(array, output):
    return image_bytes(array, "JPEG", quality=output.jpeg_quality, subsampling=0)


ENCODERS = {
    "png": lambda array, output: image_bytes(array, compress_level=output.png_compress_level),
    "jpg": _jpeg,
    "jpeg": _jpeg,
    "webp": lambda array, output: image_bytes(array, "WEBP", lossless=True),
}


def encode(array, fmt, output):
    if fmt not in ENCODERS:
        raise ValueError(f"Unsupported output {fmt}")
    return ENCODERS[fmt](array, output)


def layered(layers, output):
    parts = {"base.png": layers.base, "top.png": layers.top, "preview.png": layers.flattened}
    if layers.mask is not None:
        parts["mask.png"] = layers.mask
    yield from encode_pool().map(lambda item: (item[0], encode(item[1], "png", output)), parts.items())
    yield "manifest.json", json_bytes(dict(version=1, files=list(parts), width=layers.base.shape[1],
                                         height=layers.base.shape[0], exporter_id=output.exporter_id))
