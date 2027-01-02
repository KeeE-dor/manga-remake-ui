from types import SimpleNamespace

import pytest

from manga_remake.application import batch, flow
from manga_remake.domain.errors import EngineError, ErrorCode, PipelineStage
from manga_remake.pipeline import CancelToken, NoopCache


@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("after_write", [False, True])
@pytest.mark.parametrize("tampered", ["none", "changed", "deleted", "retry"])
def test_restart_in_artifact_write_window(tmp_path, monkeypatch, existing, after_write, tampered):
    paths = {name: tmp_path / name for name in ("first", "second", "third", "receipt")}
    artifacts = [(k, k.encode()) for k in ("first", "second", "third")]
    if existing:
        for path in paths.values():
            path.write_bytes(b"old")
    job = batch.Job(None, paths, key="test")
    batch._inspect(job, overwrite=True)
    atomic = batch.atomic

    def interrupt(path, data, previous):
        if path != paths["second"] or after_write:
            atomic(path, data, previous)
        if path == paths["second"]:
            raise OSError("simulated interruption")

    with monkeypatch.context() as patch:
        patch.setattr(batch, "atomic", interrupt)
        with pytest.raises(OSError, match="interruption"):
            batch.commit(job, artifacts, CancelToken())
    if tampered == "retry":
        batch.commit(job, artifacts, CancelToken())
        assert all(paths[k].read_bytes() == data for k, data in artifacts)
        return
    if tampered == "changed":
        paths["second"].write_bytes(b"external change")
    elif tampered == "deleted":
        # In new-file mode remove a confirmed file; in overwrite mode remove
        # an untouched original whose checksum appears only in the baseline.
        paths["third" if existing else "first"].unlink()
    resumed = batch.Job(None, paths, key="test")
    batch._inspect(resumed, overwrite=False)
    if tampered != "none":
        assert resumed.status == "conflict"
        return
    assert resumed.status == "resume"
    assert set(resumed.done) == ({"first", "second"} if after_write else {"first"})
    batch.commit(resumed, artifacts, CancelToken())
    completed = batch.Job(None, paths, key="test")
    batch._inspect(completed, overwrite=False)
    assert completed.status == "reused"


@pytest.mark.parametrize("frontend", ["cli", "gui"])
@pytest.mark.parametrize("fatal_stage", ["render", "export"])
def test_fatal_error_preserves_completed_page(tmp_path, monkeypatch, frontend, fatal_stage):
    jobs = []
    work = SimpleNamespace(runner=SimpleNamespace(config=None, cache=NoopCache()))
    fatal = EngineError(PipelineStage.SEGMENT, ErrorCode.MISSING_MODEL, "missing")

    def render(pair, token):
        if fatal_stage == "render" and pair.raw.display_name == "1":
            raise fatal
        return SimpleNamespace(layers=None, status=SimpleNamespace(value="completed"), warnings=(), reports=[])

    def artifacts(job, *args):
        if fatal_stage == "export" and job.pair.raw.display_name == "1":
            raise fatal
        yield "image", b"page"

    monkeypatch.setattr(batch, "verify_job", lambda *args: None)
    monkeypatch.setattr(flow, "verify_job", lambda *args: None)
    monkeypatch.setattr(batch, "_artifacts", artifacts)
    for i in range(4):
        page = SimpleNamespace(relative_path=str(i), display_name=str(i))
        paths = {k: tmp_path / f"{i}.{k}" for k in ("image", "receipt")}
        jobs.append(batch.Job(SimpleNamespace(raw=page), paths, renderer=render, key=str(i)))
    if frontend == "cli":
        report = batch.execute(work, jobs)
    else:
        report = flow.Flow().run(work, jobs, "fail", CancelToken(), lambda *args: None)
    assert not report["ok"]
    assert [r["status"] for r in report["rows"]] == ["completed", "failed", "cancelled", "cancelled"]
    assert report["rows"][1]["code"] == ErrorCode.MISSING_MODEL.value
    assert jobs[0].paths["image"].read_bytes() == b"page"
    assert not any(j.paths["image"].exists() for j in jobs[1:])


def test_commit_preserves_original_atomic_error_when_post_check_fails(tmp_path, monkeypatch):
    paths = {"image": tmp_path / "image.png", "receipt": tmp_path / "receipt.json"}
    paths["image"].write_bytes(b"existing")
    job = batch.Job(None, paths, key="test")
    batch._inspect(job, overwrite=True)
    real_atomic = batch.atomic

    def failing_atomic(path, data, previous):
        if path == paths["image"]:
            raise OSError("original atomic error")
        real_atomic(path, data, previous)

    def failing_digest(path):
        raise PermissionError("locked")

    monkeypatch.setattr(batch, "atomic", failing_atomic)
    monkeypatch.setattr(batch, "digest", failing_digest)
    with pytest.raises(OSError, match="original atomic error") as exc_info:
        batch.commit(job, [("image", b"new")], CancelToken())
    assert type(exc_info.value) is OSError
