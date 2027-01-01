"""Cached scores for display and automatic pair filtering. Each reset invalidates outstanding row coordinates."""
from concurrent.futures import ThreadPoolExecutor
from math import isfinite
from queue import Empty, SimpleQueue
import os

from ..domain.errors import EngineError, ErrorCode, PipelineStage
from ..engines.match import MatchEngine
from ..engines.match.feature_cache import FeatureCache
from ..inference.onnx_service import OnnxSessionManager, _default_session_factory
from ..pipeline import CancelToken
from ..pipeline.operations import Steps
from ..storage.files import log
from .dispatch import Wakeup


def _score_session(path, providers):
    """Keep the normal GPU loader and limit only CPU scoring."""
    return _default_session_factory(path, providers, background=True)


def known_score(pair, original):
    if pair.top is None:
        return None
    target = pair.top.page_id
    for decision in (pair.decision, original.decision):
        if decision.matched_page == target and decision.score is not None:
            return decision.score
        for candidate in decision.candidates:
            if candidate.page_id == target:
                return candidate.score
    return None


def _key(pair):
    return (pair.raw.content_fingerprint, pair.raw.region,
            pair.top.content_fingerprint, pair.top.region)


class _ScoreSessions(OnnxSessionManager):
    """Validate each model once per scoring pass, then reuse its loaded session."""
    def get_session(self, model_id, *, requested_device=None, precision=None):
        key = model_id, requested_device, precision
        if key not in self.verified:
            self.verified[key] = super().get_session(
                model_id, requested_device=requested_device, precision=precision,
            )
        return self.verified[key]


class PairScores:
    """Only the scoring thread touches the inference session and disk cache."""

    def __init__(self, changed, folder):
        self.changed = changed
        self.folder = folder
        self._manager = None
        self._policy = None
        self._features = None
        self.pool = ThreadPoolExecutor(1, "pair-scores")
        self.messages = SimpleQueue()
        self.wakeup = Wakeup(self.receive)
        self.token = None
        self.candidate_token = None
        self.candidate_callback = None
        self.score_context = None
        self.use_known = True
        self.drawer_job = None
        self.cache = {}
        self.scores = {}
        self.failed = set()

    def reset(self, pairs, config, models, new_book):
        self.cancel_candidates()
        self.score_context = (config, models)
        matcher = config.matching.matcher_id
        self.use_known = getattr(pairs, "score_matcher", matcher) == matcher
        if self.token:
            self.token.cancel()
        self.token = CancelToken()
        if new_book:
            self.cache.clear()
        self.scores.clear()
        self.failed.clear()
        missing = []
        for row, pair in enumerate(pairs.rows):
            if pairs.simple_strategy and not pair.decision.locked:
                pair = pairs.auto[pair.raw.page_id]
            if pair.top is None:
                continue
            if self.use_known and pairs.matrix is not None:
                score = pairs.matrix_score(row, pair.top)
                if isfinite(score):
                    self.scores[row] = score
                else:
                    self.failed.add(row)
                continue
            key = (matcher, _key(pair))
            score = known_score(pair, pairs.auto.get(pair.raw.page_id, pair)) if self.use_known else None
            if score is None:
                score = self.cache.get(key)
            if score is not None and isfinite(score):
                self.scores[row] = self.cache[key] = score
            else:
                missing.append((row, key, pair))
        if missing:
            self.pool.submit(self._run, self.token, config, models, missing)

    def cancel_candidates(self):
        if self.candidate_token is not None:
            self.candidate_token.cancel()
        self.candidate_token = self.candidate_callback = None
        self.drawer_job = None

    def score_candidates(self, raw, items, callback):
        from types import SimpleNamespace
        self.cancel_candidates()
        missing = []
        if not self.score_context:
            return
        matcher = self.score_context[0].matching.matcher_id
        for row, (top, value) in enumerate(items):
            if not self.use_known:
                items[row] = (top, None)
                value = None
            if value is not None:
                continue
            pair = SimpleNamespace(raw=raw, top=top)
            key = (matcher, _key(pair))
            if key in self.cache:
                items[row] = (top, self.cache[key])
            else:
                missing.append((row, key, pair))
        if missing and self.score_context:
            self.candidate_callback = callback
            self.candidate_token = CancelToken()
            job = (self.candidate_token, self.score_context, iter(missing))
            self.drawer_job = job
            self.pool.submit(self._finish_drawer, job)

    def _finish_drawer(self, job):
        token, context, remaining = job
        if not token.is_cancelled():
            pending = list(remaining)
            if pending:
                self._run(token, *context, pending)

    def _send(self, token, batch, values):
        if not token.is_cancelled():
            self.messages.put((token, batch, values))
            self.wakeup.post()

    def _release(self):
        if self._manager is not None:
            self._manager.verified.clear()
            self._manager.release_all()
            self._manager = None
        if self._features is not None:
            self._features.close()
            self._features = None

    def clear(self):
        self.cancel_candidates()
        if self.token:
            self.token.cancel()
        self.cache.clear()
        return self.pool.submit(self._release)

    def _engine(self, config, models):
        gpu = config.resource.use_gpu_directml and os.environ.get("MANGA_LAYOUT_FORCE_CPU") != "1"
        device = "auto" if gpu else "cpu"
        fallback = config.resource.allow_cpu_fallback
        policy = models, device, fallback, config.matching.matcher_id
        if self._manager is None or policy != self._policy:
            self._release()
            self._manager = _ScoreSessions(models, requested_device=device, allow_cpu_fallback=fallback,
                                           session_factory=_score_session)
            self._policy = policy
            self._features = FeatureCache(self.folder)
        self._manager.verified = {}
        return MatchEngine(self._manager, batch_size=8, cache=self._features)

    def _run(self, token, config, models, missing):
        if token.is_cancelled():
            return
        start = 0
        try:
            engine = self._engine(config, models)
            steps = Steps(config, token, PipelineStage.MATCH)
            matcher = config.matching.matcher_id
            log("info", "pair_scores_started", count=len(missing), matcher=matcher)
            for start in range(0, len(missing), 4):
                if token.is_cancelled():
                    return
                batch = missing[start:start + 4]
                self._score_batch(engine, steps, matcher, token, batch)
            log("info", "pair_scores_finished", device=engine.device, extracted=engine.extracted,
                count=len(missing))
        except Exception as exc:
            if not token.is_cancelled():
                log("warning", "pair_scores_failed", reason=str(exc))
                self._send(token, missing[start:], None)

    def _score_batch(self, engine, steps, matcher, token, batch):
        # Both paths run on the same worker. Give the drawer a turn
        # between main-table batches even during a long initial scan.
        job = self.drawer_job
        if token is self.token and job is not None:
            from itertools import islice
            drawer_token, context, remaining = job
            if not drawer_token.is_cancelled():
                chunk = list(islice(remaining, 8))
                if chunk:
                    self._run(drawer_token, *context, chunk)
        if token.is_cancelled():
            return
        raw = [pair.raw for _, _, pair in batch]
        tops = [pair.top for _, _, pair in batch]
        try:
            drawer = token is self.candidate_token
            matrix = engine.similarity(raw[:1] if drawer else raw, tops, matcher, token, steps=steps)
        except (EngineError, OSError) as exc:
            if token.is_cancelled():
                return
            if isinstance(exc, EngineError) and exc.code not in (ErrorCode.IO, ErrorCode.INPUT_CHANGED):
                raise
            if len(batch) > 1:
                for entry in batch:
                    self._score_batch(engine, steps, matcher, token, [entry])
                return
            log("warning", "pair_score_failed", row=batch[0][0], reason=str(exc))
            self._send(token, batch, None)
            return
        self._send(token, batch, [float(v) for v in (matrix[0] if drawer else matrix.diagonal())])

    def receive(self):
        while True:
            try:
                token, batch, values = self.messages.get_nowait()
            except Empty:
                return
            if token is self.candidate_token and not token.is_cancelled():
                for i, (row, key, _) in enumerate(batch):
                    value = values[i] if values is not None else None
                    if value is not None and isfinite(value):
                        self.cache[key] = value
                    else:
                        value = None
                    self.candidate_callback(row, value)
                continue
            if token is not self.token or token.is_cancelled():
                continue
            for i, (row, key, _) in enumerate(batch):
                if values is None or not isfinite(values[i]):
                    self.failed.add(row)
                else:
                    self.scores[row] = self.cache[key] = values[i]
            self.changed(batch[0][0], batch[-1][0])

    def close(self):
        self.cancel_candidates()
        if self.token:
            self.token.cancel()
        self.wakeup.close()
        self.pool.submit(self._release)
        self.pool.shutdown(wait=False)
