"""Summarize existing editor logs without opening pages or running inference.

Use one log per build and workload. Use the same book, window scale and route,
record the first cold page separately, then run forward/backward and random
navigation. Keep overlapped batch runs separate from idle navigation.
Rust's elapsed_ms ends at the worker/cache boundary (prefetch hits report a
literal zero). Python additionally measures the first main-canvas paint. Do
not interpret the two log clocks as comparable display latencies.
"""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import re
from statistics import median


def samples(path):
    with path.open(encoding="utf-8-sig", errors="replace") as stream:
        for line in stream:
            if "editor_page_loaded" not in line:
                continue
            if "@INFER_LOG " in line:
                try:
                    data = json.loads(line.split("@INFER_LOG ", 1)[1])
                    if data.get("event") != "editor_page_loaded":
                        continue
                    route = data["route"]
                    ready, paint = float(data["elapsed_ms"]), float(data["first_paint_ms"])
                except (AttributeError, ValueError, KeyError, TypeError):
                    continue
                yield "python", route, "ready", ready
                yield "python", route, "first_paint", paint
            else:
                clean = re.sub(r"\x1b\[[0-9;]*m", "", line)
                fields = dict(re.findall(r'(from_prefetch|from_pending|elapsed_ms)"?\s*[:=]\s*"?([\w.]+)', clean))
                if "elapsed_ms" not in fields:
                    continue
                if fields.get("from_prefetch") == "true":
                    yield "rust", "prefetch", "hit_only", None
                else:
                    route = "pending" if fields.get("from_pending") == "true" else "worker"
                    try:
                        yield "rust", route, "ready", float(fields["elapsed_ms"])
                    except ValueError:
                        continue


def summarize(path):
    groups = defaultdict(list)
    for build, route, metric, value in samples(path):
        if value is None or (math.isfinite(value) and value >= 0):
            groups[build, route, metric].append(value)
    for (build, route, metric), values in sorted(groups.items()):
        row = dict(build=build, route=route, metric=metric, count=len(values))
        if metric != "hit_only":
            values.sort()
            row.update(p50_ms=round(median(values), 3),
                       p95_ms=values[math.ceil(.95 * len(values)) - 1], max_ms=values[-1])
        yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path, nargs="+")
    args = parser.parse_args()
    for index, path in enumerate(args.logs):
        print(json.dumps(dict(run=index, metrics=list(summarize(path)))))
