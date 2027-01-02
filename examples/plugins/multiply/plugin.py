import numpy as np


def run(image, params):
    return np.clip(image.astype(np.int32) * params["gain"], 0, 255).astype(np.uint8)
