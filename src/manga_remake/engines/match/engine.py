"""Batch matching with threshold-independent feature and matrix caches."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from functools import partial
import os
import time
import numpy as np

from ...domain.config import AlgorithmId
from ...domain.errors import PipelineStage
from ...domain.types import StageReport
from ...inference.device import check_provider_policy, emit_inference_log
from ...inference.preprocess import (extract_dinov2_cls_embedding, imagenet_pad_fill,
                                    l2_normalize_embeddings, letterbox_imagenet_one)
from ...pipeline.cache import StageCacheKey, BoundedMemoryCache
from ...pipeline.stage import StageSpec
from ...pipeline.operations import Steps
from .assignment import assign, simple_match
from .manual import ManualPairs
from .pages import load_rgb

MODELS = {AlgorithmId.MATCHER_RESNET50: "matcher_resnet50.onnx",
          AlgorithmId.MATCHER_DINOV2: "dinov2_vits14.onnx"}


def _load_and_letterbox(idx, page, out, size, fill, image_cls, token):
    if token:
        token.check_cancelled(PipelineStage.MATCH)
    rgb = load_rgb(page)
    letterbox_imagenet_one(idx, rgb, out, size, fill, image_cls)


def _prepare_batch_tensor(pages, token, *, pool=None):
    if not pages:
        raise ValueError("images batch must be non-empty")
    if token:
        token.check_cancelled(PipelineStage.MATCH)
    from PIL import Image

    out = np.empty((len(pages), 3, 224, 224), dtype=np.float32)
    fill = imagenet_pad_fill(0)
    if len(pages) == 1:
        _load_and_letterbox(0, pages[0], out, 224, fill, Image, token)
        return out
    cm = (nullcontext(pool) if pool is not None
          else ThreadPoolExecutor(max_workers=min(len(pages), os.cpu_count() or 4, 8)))
    with cm as active_pool:
        futures = [active_pool.submit(_load_and_letterbox, idx, page, out, 224, fill, Image, token)
                   for idx, page in enumerate(pages)]
        try:
            for fut in futures:
                fut.result()
        except BaseException:
            for fut in futures:
                fut.cancel()
            raise
    return out


def _infer_batch(manager, tensor, model, token):
    out = manager.run_batch(model, tensor, cancel_token=token)
    features = (extract_dinov2_cls_embedding(out["last_hidden_state"])
                if model == MODELS[AlgorithmId.MATCHER_DINOV2] else out["embedding"])
    return l2_normalize_embeddings(features)


def extract_batch(manager, pages, model, token):
    return _infer_batch(manager, _prepare_batch_tensor(pages, token), model, token)


def score_matrix(raw_features, top_features):
    return raw_features @ top_features.T


def preserve_locks(raw, decisions, locks):
    checked = []
    for page, result in zip(raw, decisions, strict=True):
        if result.raw_page != page.page_id:
            raise ValueError("Assignment changed page order")
        pin = locks.get(page.page_id)
        if pin and (not result.locked or result.matched_page != pin.matched_page or result.excluded != pin.excluded):
            raise ValueError("Assignment changed a manual decision")
        checked.append(result)
    return checked


class MatchEngine:
    spec = StageSpec("match.pages", "1", PipelineStage.MATCH, ("raw_pages", "top_pages"), ("decisions",))
    # The outer runner must never memoize decisions independently of the manual state.
    cache_decisions = False

    def __init__(self, manager, *, manual=None, batch_size=8, cache=None, strategy="model", progress=None):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.manager = manager
        self.manual = manual or ManualPairs()
        self.cache = cache or BoundedMemoryCache(max_entries=4096)
        self.batch_size = batch_size
        self.strategy = strategy
        self.progress = progress
        self.extracted = 0
        self.matrix_hit = False
        self.device = "cpu"

    def _store_batch(self, batch, features, table):
        items = []
        for key, vec in zip(batch, features, strict=True):
            copied = vec.copy()
            table[key] = copied
            items.append((key, copied, vec.nbytes))
        if hasattr(self.cache, "put_batch"):
            self.cache.put_batch(items)
        else:
            for key, copied, size_bytes in items:
                self.cache.put(key, copied, size_bytes=size_bytes)
        self.extracted += len(batch)

    def _track_batches(self, batches, missing):
        done = 0
        for batch in batches:
            if self.progress:
                self.progress('提取特征', done + 1, len(missing), missing[batch[0]])
            yield batch
            done += len(batch)
            if self.progress and len(batch) > 1:
                self.progress('提取特征', done, len(missing), missing[batch[-1]])

    def _features_prefetch(self, batches, missing, model, token, steps, table, prep_pool):
        if token:
            token.check_cancelled(PipelineStage.MATCH)
        prep = partial(_prepare_batch_tensor, pool=prep_pool)
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="match-prefetch") as prefetcher:
            next_fut = prefetcher.submit(prep, [missing[k] for k in batches[0]], token)
            try:
                for idx, batch in enumerate(self._track_batches(batches, missing)):
                    if token:
                        token.check_cancelled(PipelineStage.MATCH)
                    tensor = next_fut.result()
                    next_fut = None
                    if idx + 1 < len(batches) and not (token and token.is_cancelled()):
                        next_fut = prefetcher.submit(
                            prep, [missing[k] for k in batches[idx + 1]], token
                        )
                    features = steps.run("match.features", _infer_batch, self.manager, tensor, model, token)
                    if token:
                        token.check_cancelled(PipelineStage.MATCH)
                    self._store_batch(batch, features, table)
            except BaseException:
                if next_fut is not None:
                    next_fut.cancel()
                raise

    def _features(self, pages, keys, model, token, steps):
        table, missing = {}, {}
        for page, key in zip(pages, keys):
            if key in table or key in missing:
                continue
            cached = self.cache.get(key)
            if cached is None:
                missing[key] = page
            else:
                table[key] = cached
        pending = list(missing)
        batches = [pending[start:start + self.batch_size] for start in range(0, len(pending), self.batch_size)]
        if "match.features" not in steps.bound and len(batches) > 1:
            workers = min(self.batch_size, os.cpu_count() or 4, 8)
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="match-prep") as prep_pool:
                self._features_prefetch(batches, missing, model, token, steps, table, prep_pool)
        else:
            for batch in self._track_batches(batches, missing):
                if token:
                    token.check_cancelled(PipelineStage.MATCH)
                features = steps.run("match.features", extract_batch, self.manager,
                                     [missing[key] for key in batch], model, token)
                if token:
                    token.check_cancelled(PipelineStage.MATCH)
                self._store_batch(batch, features, table)
        return np.stack([table[k] for k in keys])

    def similarity(self, raw, tops, matcher_id, token=None, *, steps=None):
        steps = steps or Steps(token=token, stage=PipelineStage.MATCH)
        if token:
            token.check_cancelled(PipelineStage.MATCH)
        self.matrix_hit = False
        if not raw or not tops:
            return np.empty((len(raw), len(tops)), np.float32)
        model = MODELS[matcher_id]
        if "match.features" in steps.bound:
            self.device, session_key = "custom", model
        else:
            if self.progress:
                self.progress('加载模型', 0, 0, raw[0])
            session = self.manager.get_session(model)
            self.device, session_key = session.actual_device, repr(session.key)
        pages = (*raw,*tops)
        keys = [StageCacheKey("match.feature",repr(steps.version("match.features")),(p.content_fingerprint,),p.region.value,
                              "rgb224",session_key,"lanczos-cls",device_key=self.device)
                for p in pages]
        key = StageCacheKey("match.similarity",repr(steps.version("match.score")),tuple(k.digest() for k in keys),
                            "all","batch",matcher_id,str(len(raw)),device_key=self.device)
        cached = self.cache.get(key)
        if cached is not None:
            self.matrix_hit = True
            return cached
        features = self._features(pages, keys, model, token, steps)
        if self.progress:
            self.progress('计算相似度', 0, 0, raw[0])
        scores = steps.run("match.score", score_matrix, features[:len(raw)], features[len(raw):])
        if scores.shape != (len(raw), len(tops)):
            raise ValueError("Wrong score matrix dimensions")
        if token:
            token.check_cancelled(PipelineStage.MATCH)
        scores.setflags(write=False)
        self.cache.put(key, scores, size_bytes=scores.nbytes)
        return scores

    def run(self, inputs, ctx):
        start = time.perf_counter()
        ctx.cancel_token.check_cancelled(PipelineStage.MATCH)
        raw, tops = inputs["raw_pages"], inputs["top_pages"]
        steps = Steps(ctx.config, ctx.cancel_token, PipelineStage.MATCH)
        locks = self.manual.active(raw, tops)
        cfg = ctx.config.matching
        count = self.extracted
        self.matrix_hit = False
        self.last_matrix = None
        if self.strategy == "model":
            check_provider_policy(self.manager, ctx.config, PipelineStage.MATCH)
            scores = self.similarity(raw, tops, cfg.matcher_id, ctx.cancel_token, steps=steps)
            self.last_matrix = scores
            decisions = steps.run("match.assign", partial(assign, progress=self.progress), raw, tops, scores, cfg.similar_threshold,
                               one_to_one=cfg.use_hungarian_matching, locks=locks, cancel_token=ctx.cancel_token)
        else:
            decisions = steps.run("match.simple", partial(simple_match, progress=self.progress), raw, tops, self.strategy, locks)
        decisions = preserve_locks(raw, decisions, locks)
        details = dict(pages=len(raw), locked=len(locks), extracted=self.extracted-count,
                       matched=sum(d.matched_page is not None for d in decisions), matrix_hit=self.matrix_hit)
        elapsed = (time.perf_counter()-start)*1000
        algorithm = cfg.matcher_id if self.strategy == "model" else self.strategy
        emit_inference_log("info","match_completed",algorithm=algorithm,elapsed_ms=elapsed,device=self.device,**details)
        report = StageReport(None, PipelineStage.MATCH, algorithm, algorithm, self.device, elapsed,
                             cache_hit=self.matrix_hit, details=dict(details, operations=steps.records))
        return {"decisions":list(decisions), "report":report}
