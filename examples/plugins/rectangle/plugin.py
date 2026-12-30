def run(mask, params):
    x, y, width, height = (params[k] for k in ("x", "y", "width", "height"))
    if min(x, y, width, height) < 0 or not width or not height:
        raise ValueError("Invalid rectangle")
    out = mask.copy()
    out[y:y+height, x:x+width] = 255
    return out
