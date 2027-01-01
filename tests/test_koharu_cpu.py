"""CPU layout options are opt-in, persisted and isolated from GPU execution."""
from dataclasses import replace

import pytest

from manga_remake.domain.config import ConfigV2, load_config_dict
from manga_remake.pipeline.cache import align_params_fingerprint, mask_params_fingerprint
from manga_remake.storage.files import config_dict


@pytest.mark.parametrize("percent", [25, 50, 75, 100])
def test_layout_cpu_options(percent):
    base = ConfigV2()
    cpu = replace(base.resource, use_gpu_directml=False)
    light = replace(cpu, koharu_light=True, koharu_percent=percent)
    assert cpu.effective_koharu_percent is None
    assert light.effective_koharu_percent == percent
    assert replace(light, use_gpu_directml=True).effective_koharu_percent is None
    config = replace(base, resource=light)
    assert load_config_dict(config_dict(config)).resource.effective_koharu_percent == percent
    for key in (align_params_fingerprint, mask_params_fingerprint):
        assert key(config) != key(replace(base, resource=cpu))


def test_detection_canvas_preserves_small_pages():
    from manga_remake.layout.runtime import _canvas_size
    assert _canvas_size(600, 900, 100) == (600, 900, 912)
    assert _canvas_size(600, 900, 25) == (150, 225, 384)
    assert _canvas_size(2030, 2880, 40) == (812, 1152, 1152)
    assert _canvas_size(4000, 2000, 100) == (1920, 960, 1920)
