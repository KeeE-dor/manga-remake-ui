from types import SimpleNamespace

import pytest
import torch

from manga_remake.layout import apex_runtime
from manga_remake.layout.apex_model import Decoder, HybridEncoder, KoharuLayout


@pytest.mark.parametrize("shape, expected", [
    ((1, 20000), (1, 1536)), ((20000, 1), (1536, 1)), ((300, 400), (864, 1152)),
])
def test_resize_keeps_both_axes_positive(shape, expected):
    model = SimpleNamespace(config={"area": 1024**2, "long_side": 1536})
    assert KoharuLayout.size_for(model, *shape) == expected
    with pytest.raises(ValueError, match="positive"):
        KoharuLayout.size_for(model, 0, shape[1])


def test_shape_caches_and_device_handoff(monkeypatch):
    encoder = SimpleNamespace(c=8, places={})
    attention = SimpleNamespace(share=None)
    decoder = SimpleNamespace(anchors={}, project=None, layers=[SimpleNamespace(cross_attn=attention)])
    net = SimpleNamespace(detector=SimpleNamespace(encoder=encoder, decoder=decoder))
    net.clear_device_cache = lambda: KoharuLayout.clear_device_cache(net)
    moves = []
    net.to = moves.append
    detector = apex_runtime.ApexDetector.__new__(apex_runtime.ApexDetector)
    detector.net, detector._on_device = net, "cpu"
    monkeypatch.setattr(apex_runtime, "_release_cuda", lambda: moves.append("release"))
    for target in ("cuda", "cpu", "cuda", "cpu"):
        for width in (3, 4, 5):
            place = HybridEncoder.place(encoder, 2, width, "cpu")
            anchors = Decoder.anchors_for(decoder, [(2, width)], "cpu")
            assert HybridEncoder.place(encoder, 2, width, "cpu") is place
            assert Decoder.anchors_for(decoder, [(2, width)], "cpu") is anchors
            assert len(encoder.places) == len(decoder.anchors) == 1
        decoder.project = attention.share = torch.ones(1)
        detector.move_to(target)
        detector.move_to(target)
        assert not encoder.places and not decoder.anchors
        assert decoder.project is attention.share is None
    assert moves == ["cuda", "cpu", "release"] * 2


def test_decoder_accepts_fewer_locations_than_queries():
    decoder = Decoder(layers=1).eval()
    with torch.inference_mode():
        logits, boxes, queries = decoder([torch.zeros(1, 256, h, 1) for h in (4, 2, 1)])
    assert logits.shape[1] == boxes.shape[1] == queries.shape[1] == 7
