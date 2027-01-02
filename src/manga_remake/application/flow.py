"""One-page lookahead, one inference owner, one write in flight."""
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from time import monotonic

from ..domain.errors import EngineError, FATAL_BATCH_CODES, PipelineStage
from ..engines.match import load_rgb
from ..pipeline import CancelToken
from ..storage.files import log
from .batch import (
    _row,
    batch_stage_cache,
    commit,
    fail_row,
    outcome_info,
    prepare_write_args,
    verify_job,
    verify_reused,
)


def _timed_commit(row, *args):
    start = monotonic()
    try:
        commit(*args)
    finally:
        row["export_sec"] = max(0.0, monotonic() - start)


def _settle_write(pending, on_page_done):
    if pending is None:
        return None
    idx, job, row, info, fut, page_sec = pending
    try:
        fut.result()
    except (OSError, EngineError, ValueError) as exc:
        fail_row(row, exc, idx)
    else:
        row.update(info)
    if on_page_done is not None:
        on_page_done(job, row, page_sec)
    return None


def _finish(rows, policy, peak, *, elapsed_sec, model_load_sec, export_sec):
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
    timing = dict(elapsed_sec=elapsed_sec, model_load_sec=model_load_sec, export_sec=export_sec)
    log("info", "queue_finished", depth=peak, **timing, **summary)
    return dict(
        ok=bool(rows) and not bad.intersection(counts),
        dry_run=False,
        rows=rows,
        counts=dict(counts),
        summary=summary,
        timing=timing,
    )


class Flow:
    def __init__(self):
        self.paused = Event()
        self.peak = 0
        self._recent_intervals: deque[float] = deque(maxlen=10)
        self._reset_progress(0)

    def toggle(self):
        if self.paused.is_set():
            self.paused.clear()
        else:
            self.paused.set()

    def gate(self, token):
        from time import sleep
        if not self.paused.is_set() or token.is_cancelled():
            return 0.0
        self._pause_start = monotonic()
        while self.paused.is_set() and not token.is_cancelled():
            sleep(.05)
        duration = max(0.0, monotonic() - self._pause_start)
        self.paused_sec += duration
        self._pause_start = None
        return duration

    def active_time(self, start):
        now = monotonic() if self._pause_start is None else self._pause_start
        return max(0.0, now - start - self.paused_sec)

    def _reset_progress(self, total_pages: int) -> None:
        self.done_pages = 0
        self.total_pages = total_pages
        self.avg_sec_per_page = None
        self.eta_seconds = None
        self.model_load_sec = self.export_sec = 0.0
        self.paused_sec = 0.0
        self._pause_start = None
        self.total_elapsed_sec = 0.0
        self._recent_intervals.clear()
        self.timing = ""

    def _update_progress(self, row, page_sec):
        self.done_pages += 1
        if row["status"] in ("completed", "needs_review"):
            sample = max(0.0, page_sec - row.get("model_load_sec", 0.0))
            self._recent_intervals.append(sample)
        if len(self._recent_intervals) < 3:
            return
        mean = sum(self._recent_intervals) / len(self._recent_intervals)
        self.avg_sec_per_page = mean
        self.eta_seconds = mean * max(0, self.total_pages - self.done_pages)
        self.timing = f"{mean:.2f} s/page · ETA {self.eta_seconds:.1f} s"

    def _run_async_page(self, work, job, row, idx, total, token, notify,
                        decoded, writer, pending_write, on_page_done):
        page_start = monotonic()
        try:
            token.check_cancelled(PipelineStage.EXPORT)
            verify_job(work, job, "render")
            if job.renderer is not None:
                outcome = job.renderer(job.pair, token)
            else:
                inputs = decoded.result() if decoded is not None else decode(job.pair)
                outcome = work.render_inputs(job.pair, token, inputs)
            row["model_load_sec"] = getattr(outcome, "model_load_sec", 0.0)
            self.model_load_sec += row["model_load_sec"]
            info = outcome_info(outcome)
            write_args = prepare_write_args(work, job, outcome.layers, CancelToken(), "render")
        except (OSError, EngineError, ValueError) as exc:
            page_sec = max(0.0, monotonic() - page_start)
            pending_write = _settle_write(pending_write, on_page_done)
            fail_row(row, exc, idx)
            if on_page_done is not None:
                on_page_done(job, row, page_sec)
            return pending_write

        # Only the unhidden part of the previous write slows down this page.
        pending_write = _settle_write(pending_write, on_page_done)
        page_sec = max(0.0, monotonic() - page_start)
        try:
            token.check_cancelled(PipelineStage.EXPORT)
        except EngineError as exc:
            fail_row(row, exc, idx)
            if on_page_done is not None:
                on_page_done(job, row, page_sec)
            return None
        notify("export", idx + 1, total)
        return (idx, job, row, info, writer.submit(_timed_commit, row, *write_args), page_sec)

    def _run_sync_page(self, work, job, row, idx, total, token, notify, on_page_done):
        page_start = monotonic()
        try:
            token.check_cancelled(PipelineStage.EXPORT)
            verify_job(work, job, "render")
            if job.status == "reused":
                row.update(verify_reused(job))
            else:
                notify("export", idx + 1, total)
                _timed_commit(row, *prepare_write_args(work, job, job.edited, token, "render"))
                row.update(status="completed")
        except (OSError, EngineError, ValueError) as exc:
            fail_row(row, exc, idx)
        if on_page_done is not None:
            on_page_done(job, row, max(0.0, monotonic() - page_start))

    def run(self, work, jobs, policy, token, notify, on_page_done=None):
        start = monotonic()
        work_total = sum(1 for j in jobs if j.status in ("ready", "resume"))
        self._reset_progress(work_total)
        callback = on_page_done

        def settle(job, row, page_sec=None):
            if row.get("code") in FATAL_BATCH_CODES:
                token.cancel()
            self.export_sec += row.get("export_sec", 0.0)
            if job.status in ("ready", "resume") and row["status"] != "cancelled":
                self._update_progress(row, page_sec)
            if callback:
                callback(job, row)

        on_page_done = settle
        rows = [_row(job) for job in jobs]
        pending_write = None
        upcoming_idx = None
        upcoming_fut = None
        render_count = sum(1 for j in jobs if eligible(j) and len(j.done) < len(j.paths) - 1)
        with (batch_stage_cache(work, render_count),
              ThreadPoolExecutor(1, "decode") as reader,
              ThreadPoolExecutor(1, "write") as writer):
            try:
                for i, job in enumerate(jobs):
                    if rows[i].get("code") in FATAL_BATCH_CODES:
                        token.cancel()
                    self.gate(token)
                    if token.is_cancelled():
                        pending_write = _settle_write(pending_write, on_page_done)
                        for j, row in zip(jobs[i:], rows[i:]):
                            if row["status"] in ("ready", "resume", "reused"):
                                row["status"] = "cancelled"
                                on_page_done(j, row)
                        break
                    notify("render", i + 1, len(jobs))
                    initial_status = job.status
                    decoded = upcoming_fut if upcoming_idx == i else None
                    if upcoming_idx == i:
                        upcoming_idx = upcoming_fut = None
                    if upcoming_fut is None and not token.is_cancelled():
                        next_idx = next((k for k in range(i + 1, len(jobs)) if _needs_decode(jobs[k])), None)
                        if next_idx is not None:
                            upcoming_idx = next_idx
                            upcoming_fut = reader.submit(decode, jobs[next_idx].pair)
                    self.peak = max(self.peak, 1 + int(upcoming_fut is not None) + int(pending_write is not None))
                    if initial_status in ("ready", "resume", "reused"):
                        if eligible(job) and len(job.done) < len(job.paths) - 1:
                            pending_write = self._run_async_page(
                                work, job, rows[i], i, len(jobs), token, notify,
                                decoded, writer, pending_write, on_page_done,
                            )
                        else:
                            pending_write = _settle_write(pending_write, on_page_done)
                            self._run_sync_page(work, job, rows[i], i, len(jobs), token, notify, on_page_done)
            finally:
                if upcoming_fut is not None:
                    upcoming_fut.cancel()
                pending_write = _settle_write(pending_write, on_page_done)
        self.total_elapsed_sec = self.active_time(start)
        return _finish(rows, policy, self.peak, elapsed_sec=self.total_elapsed_sec,
                       model_load_sec=self.model_load_sec, export_sec=self.export_sec)


def eligible(job):
    return job.status in ("ready", "resume") and job.edited is None


def _needs_decode(job) -> bool:
    return eligible(job) and job.renderer is None and len(job.done) < len(job.paths) - 1


def decode(pair):
    return dict(base_rgb=load_rgb(pair.raw), top_rgb=load_rgb(pair.top))
