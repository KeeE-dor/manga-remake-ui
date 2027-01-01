"""One-page lookahead, one inference owner, one write in flight."""
from collections import Counter, deque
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


def _finish(rows, policy, peak, *, elapsed_sec=None, warmup_sec=None):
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
    extra = {}
    if elapsed_sec is not None:
        extra["elapsed_sec"] = round(elapsed_sec, 2)
    if warmup_sec is not None:
        extra["warmup_sec"] = round(warmup_sec, 2)
    log("info", "queue_finished", depth=peak, **extra, **summary)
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
        self.done_pages: int = 0
        self.total_pages: int = 0
        self.avg_sec_per_page: float | None = None
        self.eta_seconds: float | None = None
        self.warmup_sec: float | None = None
        self.total_elapsed_sec: float = 0.0
        self._last_active_elapsed: float = 0.0
        self._recent_intervals: deque[float] = deque(maxlen=10)

    def toggle(self):
        if self.paused.is_set():
            self.paused.clear()
        else:
            self.paused.set()

    def gate(self, token):
        from time import sleep
        if not self.paused.is_set() or token.is_cancelled():
            return 0.0
        pause_start = monotonic()
        while self.paused.is_set() and not token.is_cancelled():
            sleep(.05)
        return max(0.0, monotonic() - pause_start)

    def _reset_progress(self, total_pages: int) -> None:
        self.done_pages = 0
        self.total_pages = total_pages
        self.avg_sec_per_page = None
        self.eta_seconds = None
        self.warmup_sec = None
        self.total_elapsed_sec = 0.0
        self._last_active_elapsed = 0.0
        self._recent_intervals.clear()
        self.timing = ""

    def _update_progress(
        self, start: float, paused_total: float, work_done: int, work_total: int, page_sec: float | None = None
    ) -> None:
        active_elapsed = max(0.0, monotonic() - start - paused_total)
        self.total_elapsed_sec = active_elapsed
        if work_done == 1:
            sample = active_elapsed if page_sec is None else max(0.0, page_sec)
            self.warmup_sec = sample
            self._last_active_elapsed = active_elapsed
            mean = sample
        else:
            interval = (
                max(0.0, active_elapsed - self._last_active_elapsed)
                if page_sec is None
                else max(0.0, page_sec)
            )
            self._last_active_elapsed = active_elapsed
            self._recent_intervals.append(interval)
            mean = sum(self._recent_intervals) / len(self._recent_intervals)
        remaining = max(0, work_total - work_done)
        self.done_pages = work_done
        self.avg_sec_per_page = mean
        self.eta_seconds = mean * remaining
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
            info = outcome_info(outcome)
            write_args = prepare_write_args(work, job, outcome.layers, CancelToken(), "render")
        except (OSError, EngineError, ValueError) as exc:
            page_sec = max(0.0, monotonic() - page_start)
            pending_write = _settle_write(pending_write, on_page_done)
            fail_row(row, exc, idx)
            if on_page_done is not None:
                on_page_done(job, row, page_sec)
            return pending_write

        page_sec = max(0.0, monotonic() - page_start)
        pending_write = _settle_write(pending_write, on_page_done)
        try:
            token.check_cancelled(PipelineStage.EXPORT)
        except EngineError as exc:
            fail_row(row, exc, idx)
            if on_page_done is not None:
                on_page_done(job, row, page_sec)
            return None
        notify("export", idx + 1, total)
        return (idx, job, row, info, writer.submit(commit, *write_args), page_sec)

    def _run_sync_page(self, work, job, row, idx, total, token, notify, on_page_done):
        page_start = monotonic()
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
            on_page_done(job, row, max(0.0, monotonic() - page_start))

    def run(self, work, jobs, policy, token, notify, on_page_done=None):
        start = monotonic()
        paused_total = 0.0
        work_total = sum(1 for j in jobs if j.status in ("ready", "resume"))
        work_done = 0
        self._reset_progress(work_total)
        callback = on_page_done

        def settle(job, row, page_sec=None):
            nonlocal work_done
            if job.status in ("ready", "resume") and row["status"] != "cancelled":
                work_done += 1
                self._update_progress(start, paused_total, work_done, work_total, page_sec)
            if callback:
                callback(job, row)

        on_page_done = settle
        rows = [_row(job) for job in jobs]
        pending_write = None
        decoded = None
        with ThreadPoolExecutor(1, "decode") as reader, ThreadPoolExecutor(1, "write") as writer:
            try:
                for i, job in enumerate(jobs):
                    paused_total += self.gate(token)
                    if token.is_cancelled():
                        pending_write = _settle_write(pending_write, on_page_done)
                        for j, row in zip(jobs[i:], rows[i:]):
                            if row["status"] in ("ready", "resume", "reused"):
                                row["status"] = "cancelled"
                                on_page_done(j, row)
                        break
                    notify("render", i + 1, len(jobs))
                    initial_status = job.status
                    next_job = jobs[i + 1] if i + 1 < len(jobs) else None
                    upcoming = None
                    if next_job and eligible(next_job) and not token.is_cancelled():
                        upcoming = reader.submit(decode, next_job.pair)
                    self.peak = max(self.peak, 1 + int(upcoming is not None) + int(pending_write is not None))
                    if initial_status in ("ready", "resume", "reused"):
                        if eligible(job) and len(job.done) < len(job.paths) - 1:
                            pending_write = self._run_async_page(
                                work, job, rows[i], i, len(jobs), token, notify,
                                decoded, writer, pending_write, on_page_done,
                            )
                        else:
                            pending_write = _settle_write(pending_write, on_page_done)
                            self._run_sync_page(work, job, rows[i], i, len(jobs), token, notify, on_page_done)
                    decoded = upcoming
            finally:
                pending_write = _settle_write(pending_write, on_page_done)
        self.total_elapsed_sec = max(0.0, monotonic() - start - paused_total)
        return _finish(rows, policy, self.peak, elapsed_sec=self.total_elapsed_sec, warmup_sec=self.warmup_sec)


def eligible(job):
    return job.status in ("ready", "resume") and job.edited is None


def decode(pair):
    return dict(base_rgb=load_rgb(pair.raw), top_rgb=load_rgb(pair.top))
