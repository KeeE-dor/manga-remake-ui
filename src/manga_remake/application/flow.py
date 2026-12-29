"""One-page lookahead, one inference owner, one write in flight."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from time import monotonic

from ..domain.errors import PipelineStage
from ..engines.match import load_rgb
from ..storage.files import log
from .batch import execute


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

    def gate(self,token):
        from time import sleep
        while self.paused.is_set() and not token.is_cancelled():
            sleep(.05)

    def run(self,work,jobs,policy,token,notify):
        start = monotonic()
        rows = []
        with ThreadPoolExecutor(1,"decode") as reader, ThreadPoolExecutor(1,"write") as writer:
            decoded = None
            for i,job in enumerate(jobs):
                self.gate(token)
                notify("render",i+1,len(jobs))
                next_job = jobs[i+1] if i+1<len(jobs) else None
                upcoming = None
                if next_job and eligible(next_job) and not token.is_cancelled():
                    upcoming = reader.submit(decode,next_job.pair)
                self.peak = max(self.peak,1+int(upcoming is not None))
                def render(pair, cancel):
                    inputs = decoded.result() if decoded else decode(pair)
                    return work.render_inputs(pair,cancel,inputs)
                job.renderer = render
                job.writer = writer
                try:
                    result = execute(work,[job],policy=policy,token=token,
                                     progress=lambda stage,*_:notify(stage,i+1,len(jobs)))
                finally:
                    job.renderer = job.writer = None
                rows.extend(result["rows"])
                decoded = upcoming
                mean = (monotonic()-start)/(i+1)
                self.timing = f"{mean:.2f} s/page · ETA {mean*(len(jobs)-i-1):.1f} s"
        counts = Counter(r["status"] for r in rows)
        bad = {"failed","cancelled","unpaired"} | (set() if policy=="skip" else {"conflict"})
        review = counts["needs_review"]
        summary = dict(processed=counts["completed"]+review,review=review,reused=counts["reused"],
                       failed=counts["failed"]+counts["unpaired"],conflict=counts["conflict"],
                       cancelled=counts["cancelled"],excluded=counts["excluded"])
        log("info","queue_finished",depth=self.peak,**summary)
        return dict(ok=bool(rows) and not bad.intersection(counts),dry_run=False,rows=rows,
                    counts=dict(counts),summary=summary)


def eligible(job):
    return job.status in ("ready","resume") and job.edited is None


def decode(pair):
    return dict(base_rgb=load_rgb(pair.raw),top_rgb=load_rgb(pair.top))
