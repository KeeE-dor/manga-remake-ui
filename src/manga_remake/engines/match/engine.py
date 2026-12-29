"""Batch matching with threshold-independent feature and matrix caches."""
import time
import numpy as np

from ...domain.config import AlgorithmId
from ...domain.errors import PipelineStage
from ...domain.types import StageReport
from ...inference.device import check_provider_policy, emit_inference_log
from ...inference.preprocess import (extract_dinov2_cls_embedding, l2_normalize_embeddings,
                                    preprocess_imagenet_letterbox_rgb)
from ...pipeline.cache import StageCacheKey, BoundedMemoryCache
from ...pipeline.stage import StageSpec
from .assignment import assign, simple_match
from .manual import ManualPairs
from .pages import load_rgb

MODELS = {AlgorithmId.MATCHER_RESNET50: "matcher_resnet50.onnx",
          AlgorithmId.MATCHER_DINOV2: "dinov2_vits14.onnx"}


class MatchEngine:
    spec = StageSpec("match.pages", "1", PipelineStage.MATCH, ("raw_pages", "top_pages"), ("decisions",))
    # The outer runner must never memoize decisions independently of the manual state.
    cache_decisions = False

    def __init__(self, manager, *, manual=None, batch_size=8, cache=None, strategy="model"):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.manager = manager
        self.manual = manual or ManualPairs()
        self.cache = cache or BoundedMemoryCache(max_entries=4096)
        self.batch_size = batch_size
        self.strategy = strategy
        self.extracted = 0
        self.matrix_hit = False
        self.device = "cpu"

    def _features(self, pages, keys, model, token):
        table, missing = {}, {}
        for page,key in zip(pages,keys):
            if key in table or key in missing:
                continue
            cached = self.cache.get(key)
            if cached is None:
                missing[key] = page
            else:
                table[key] = cached
        pending = list(missing)
        for start in range(0,len(pending),self.batch_size):
            if token:
                token.check_cancelled(PipelineStage.MATCH)
            batch = pending[start:start+self.batch_size]
            tensor = preprocess_imagenet_letterbox_rgb([load_rgb(missing[key]) for key in batch])
            out = self.manager.run_batch(model, tensor, cancel_token=token)
            features = (extract_dinov2_cls_embedding(out["last_hidden_state"])
                        if model == MODELS[AlgorithmId.MATCHER_DINOV2] else out["embedding"])
            for key,vec in zip(batch, l2_normalize_embeddings(features), strict=True):
                table[key] = vec.copy()
                self.cache.put(key, table[key], size_bytes=vec.nbytes)
            self.extracted += len(batch)
        return np.stack([table[k] for k in keys])

    def similarity(self, raw, tops, matcher_id, token=None):
        if token:
            token.check_cancelled(PipelineStage.MATCH)
        self.matrix_hit = False
        if not raw or not tops:
            return np.empty((len(raw), len(tops)), np.float32)
        model = MODELS[matcher_id]
        session = self.manager.get_session(model)
        self.device = session.actual_device
        pages = (*raw,*tops)
        keys = [StageCacheKey("match.feature","1",(p.content_fingerprint,),p.region.value,
                              "rgb224",repr(session.key),"lanczos-cls",device_key=self.device)
                for p in pages]
        key = StageCacheKey("match.similarity","1",tuple(k.digest() for k in keys),
                            "all","batch",matcher_id,str(len(raw)),device_key=self.device)
        cached = self.cache.get(key)
        if cached is not None:
            self.matrix_hit = True
            return cached
        features = self._features(pages, keys, model, token)
        scores = features[:len(raw)] @ features[len(raw):].T
        scores.setflags(write=False)
        self.cache.put(key, scores, size_bytes=scores.nbytes)
        return scores

    def run(self, inputs, ctx):
        start = time.perf_counter()
        ctx.cancel_token.check_cancelled(PipelineStage.MATCH)
        raw, tops = inputs["raw_pages"], inputs["top_pages"]
        locks = self.manual.active(raw, tops)
        cfg = ctx.config.matching
        count = self.extracted
        self.matrix_hit = False
        if self.strategy == "model":
            check_provider_policy(self.manager, ctx.config, PipelineStage.MATCH)
            scores = self.similarity(raw, tops, cfg.matcher_id, ctx.cancel_token)
            decisions = assign(raw, tops, scores, cfg.similar_threshold,
                               one_to_one=cfg.use_hungarian_matching, locks=locks, cancel_token=ctx.cancel_token)
        else:
            decisions = simple_match(raw, tops, self.strategy, locks)
        details = dict(pages=len(raw), locked=len(locks), extracted=self.extracted-count,
                       matched=sum(d.matched_page is not None for d in decisions), matrix_hit=self.matrix_hit)
        elapsed = (time.perf_counter()-start)*1000
        algorithm = cfg.matcher_id if self.strategy == "model" else self.strategy
        emit_inference_log("info","match_completed",algorithm=algorithm,elapsed_ms=elapsed,device=self.device,**details)
        report = StageReport(None, PipelineStage.MATCH, algorithm, algorithm, self.device, elapsed,
                             cache_hit=self.matrix_hit, details=details)
        return {"decisions":list(decisions), "report":report}
