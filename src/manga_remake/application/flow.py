"""One-page lookahead, one inference owner, one write in flight."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from time import monotonic

from ..domain.errors import EngineError, PipelineStage
from ..engines.match import load_rgb
from ..pipeline import CancelToken
from ..storage.files import log
from .batch import (
    _row,
    commit,
    fail_row,
    outcome_info,
    prepare_write_args,
    verify_job,
    verify_reused,
)


def _settle_write(pending, on_page_done):
    if pending is None:
        return None
    idx, job, row, info, fut = pending
    try:
        fut.result()
    except (OSError, EngineError, ValueError) as exc:
        fail_row(row, exc, idx)
    else:
        row.update(info)
    if on_page_done is not None:
        on_page_done(job, row)
    return None


def _finish(rows, policy, peak):
    counts = Counter(r["status"] for r in rows)
    bad = {"failed", "cancelled", "unpaired"} | (set() if policy == "skip" else {"conflict"})
    review = counts["needs_review"]
    summary = dict(
        processed=counts["completed"] + review,
        review=review,
        reused=counts["reused"],
        failed=counts["failed"] + counts["unpaired"],
        conflict=counts["conflict"],
        cancelled=counts["cancelled"],
        excluded=counts["excluded"],
    )
    log("info", "queue_finished", depth=peak, **summary)
    return dict(
        ok=bool(rows) and not bad.intersection(counts),
        dry_run=False,
        rows=rows,
        counts=dict(counts),
        summary=summary,
    )


class Flow:
    def __init__(self):
        self.paused = Event()
        self.peak = 0
        self.timing = ""

    def toggle(self):
        if self.paused.is_set():
            self.paused.clear()
        else:
            self.paused.set()

    def gate(self, token):
        from time import sleep
        while self.paused.is_set() and not token.is_cancelled():
            sleep(.05)

    def _run_async_page(self, work, job, row, idx, total, token, notify,
                        decoded, writer, pending_write, on_page_done):
        try:
            token.check_cancelled(PipelineStage.EXPORT)
            verify_job(work, job, "render")
            if job.renderer is not None:
                outcome = job.renderer(job.pair, token)
            else:
                inputs = decoded.result() if decoded is not None else decode(job.pair)
                outcome = work.render_inputs(job.pair, token, inputs)
            info = outcome_info(outcome)
            write_args = prepare_write_args(work, job, outcome.layers, CancelToken(), "render")
        except (OSError, EngineError, ValueError) as exc:
            pending_write = _settle_write(pending_write, on_page_done)
            fail_row(row, exc, idx)
            if on_page_done is not None:
                on_page_done(job, row)
            return pending_write

        pending_write = _settle_write(pending_write, on_page_done)
        try:
            token.check_cancelled(PipelineStage.EXPORT)
        except EngineError as exc:
            fail_row(row, exc, idx)
            if on_page_done is not None:
                on_page_done(job, row)
            return None
        notify("export", idx + 1, total)
        return (idx, job, row, info, writer.submit(commit, *write_args))

    def _run_sync_page(self, work, job, row, idx, total, token, notify, on_page_done):
        try:
            token.check_cancelled(PipelineStage.EXPORT)
            verify_job(work, job, "render")
            if job.status == "reused":
                row.update(verify_reused(job))
            else:
                notify("export", idx + 1, total)
                commit(*prepare_write_args(work, job, job.edited, token, "render"))
                row.update(status="completed")
        except (OSError, EngineError, ValueError) as exc:
            fail_row(row, exc, idx)
        if on_page_done is not None:
            on_page_done(job, row)

    def run(self, work, jobs, policy, token, notify, on_page_done=None):
        start = monotonic()
        rows = [_row(job) for job in jobs]
        pending_write = None
        decoded = None
        with ThreadPoolExecutor(1, "decode") as reader, ThreadPoolExecutor(1, "write") as writer:
            try:
                for i, job in enumerate(jobs):
                    self.gate(token)
                    notify("render", i + 1, len(jobs))
                    next_job = jobs[i + 1] if i + 1 < len(jobs) else None
                    upcoming = None
                    if next_job and eligible(next_job) and not token.is_cancelled():
                        upcoming = reader.submit(decode, next_job.pair)
                    self.peak = max(self.peak, 1 + int(upcoming is not None) + int(pending_write is not None))
                    if job.status in ("ready", "resume", "reused"):
                        if eligible(job) and len(job.done) < len(job.paths) - 1:
                            pending_write = self._run_async_page(
                                work, job, rows[i], i, len(jobs), token, notify,
                                decoded, writer, pending_write, on_page_done,
                            )
                        else:
                            pending_write = _settle_write(pending_write, on_page_done)
                            self._run_sync_page(work, job, rows[i], i, len(jobs), token, notify, on_page_done)
                    decoded = upcoming
                    mean = (monotonic() - start) / (i + 1)
                    self.timing = f"{mean:.2f} s/page · ETA {mean * (len(jobs) - i - 1):.1f} s"
            finally:
                pending_write = _settle_write(pending_write, on_page_done)
        return _finish(rows, policy, self.peak)


def eligible(job):
    return job.status in ("ready", "resume") and job.edited is None


def decode(pair):
    return dict(base_rgb=load_rgb(pair.raw), top_rgb=load_rgb(pair.top))
