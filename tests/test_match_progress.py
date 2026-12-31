from types import SimpleNamespace

import numpy as np
from PIL import Image

from manga_remake.application.workflow import Workspace
from manga_remake.domain.config import ConfigV2
from manga_remake.engines.match import engine


def test_match_progress_batches_and_cache(tmp_path, monkeypatch):
    raw, top = tmp_path / 'raw', tmp_path / 'top'
    for side, folder in enumerate((raw, top)):
        folder.mkdir()
        for i in range(5):
            Image.new('RGB', (12, 16), (side, i, 50)).save(folder / f'{i}.png')

    work = Workspace(ConfigV2(), tmp_path)
    session = SimpleNamespace(actual_device='cpu', key='test')
    manager = SimpleNamespace(get_session=lambda _: session)
    monkeypatch.setattr(work, 'sessions', lambda: manager)
    monkeypatch.setattr(engine, 'check_provider_policy', lambda *_: None)
    monkeypatch.setattr(engine, '_infer_batch', lambda _, tensor, *_args: np.ones((len(tensor), 4), np.float32))
    events = []
    work.runner.progress = lambda *event: events.append(event)
    work.match(raw, top, 'model')
    assert events[0] == ('match:扫描底图:0.png', 1, 5)
    assert events[9] == ('match:扫描顶图:4.png', 5, 5)
    assert [e[1] for e in events if e[0].startswith('match:提取特征:')] == [1, 8, 9, 10]
    assert events[-1] == ('match:算法匹配:4.png', 5, 5)
    events.clear()
    work.match(raw, top, 'model')
    assert not any(e[0].startswith('match:提取特征:') for e in events)
    assert events[-1] == ('match:算法匹配:4.png', 5, 5)
    work.match(raw, top, 'order')
    assert events[-1] == ('match:页数匹配:4.png', 5, 5)
    work.close()
