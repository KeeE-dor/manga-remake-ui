"""Threshold-aware integer Hungarian and many-to-one greedy matching."""
from dataclasses import replace
import numpy as np

from ...domain.types import MatchCandidate, MatchStatus, PairDecision
from ...domain.errors import PipelineStage
from .pages import name_key

REVIEW_GAP = 0.03


def _augment(cost, row, u, v, owner):
    owner[0] = row
    j = 0
    prev = [0] * len(owner)
    slack = [float("inf")] * len(owner)
    used = set()
    while owner[j]:
        used.add(j)
        i = owner[j]
        delta = float("inf")
        for k, weight in enumerate(cost[i - 1], 1):
            if k in used:
                continue
            reduced = weight - u[i] - v[k]
            if reduced < slack[k]:
                slack[k], prev[k] = reduced, j
            if slack[k] < delta:
                delta, nxt = slack[k], k
        for k in range(len(owner)):
            if k in used:
                u[owner[k]] += delta
                v[k] -= delta
            else:
                slack[k] -= delta
        j = nxt
    while j:
        owner[j] = owner[prev[j]]
        j = prev[j]


def hungarian(sim, threshold, cancel_token=None, *, on_row=None):
    """One dummy column per raw page. Prefer cardinality, then score, then legacy ties."""
    n, m = sim.shape
    if not n or not m:
        return {}
    ties = n * m <= 10_000
    stride = n * n * m + 1 if ties else 1
    bonus = n * (20_000 * stride + (n * m if ties else 0)) + 1
    allowed = np.isfinite(sim) & (sim >= np.float32(threshold))
    cost = []
    for i, row in enumerate(sim):
        scores = np.floor((np.clip(row.astype(float), -1, 1) + 1) * 10_000 + .5)
        cost.append([1 if not allowed[i,j] else -bonus - int(x) * stride -
                     ((n-i)*(m-j) if ties else 0) for j,x in enumerate(scores)] + [0]*n)
    u, v, owner = [0]*(n+1), [0]*(n+m+1), [0]*(n+m+1)
    for row in range(1, n+1):
        if cancel_token:
            cancel_token.check_cancelled(PipelineStage.MATCH)
        if on_row:
            on_row(row - 1)
        # A row without an eligible edge can only take a dummy. Leaving it
        # unmatched avoids searching all previous dummies at high thresholds.
        if allowed[row - 1].any():
            _augment(cost, row, u, v, owner)
    return {i-1: j for j, i in enumerate(owner[1:m+1]) if i and allowed[i-1,j]}


def _decision(page, tops, row, col, pinned, threshold):
    ranked = sorted(np.flatnonzero(np.isfinite(row)), key=lambda j: -row[j])
    picks = tuple(MatchCandidate(tops[j].page_id, float(row[j])) for j in ranked[:3])
    gap = float(row[ranked[0]] - row[ranked[1]]) if len(ranked) > 1 else None
    if pinned is not None:
        return replace(pinned, candidates=picks, second_best_gap=gap)
    if col is None:
        score = picks[0].score if picks else None
        reason = "无效特征或空白页（无可用相似度）"
        if score is not None:
            reason = (f"低于阈值（最高 {score:.4f} < {threshold:.2f}）" if score < threshold
                      else "全局分配未选中（候选已被更优配对占用）")
        return PairDecision.auto(page.page_id, None, score, picks, MatchStatus.UNMATCHED, reason, gap)
    review = gap is not None and gap < np.float32(REVIEW_GAP)
    status = MatchStatus.NEEDS_REVIEW if review else MatchStatus.CONFIRMED
    reason = f"次优差距过小（{gap:.4f} < {REVIEW_GAP:.2f}），疑似重复封面或相似页" if review else None
    return PairDecision.auto(page.page_id, tops[col].page_id, float(row[col]), picks, status, reason, gap)


def assign(raw, tops, scores, threshold=.75, *, one_to_one=True, locks=None, cancel_token=None, progress=None):
    sim = np.asarray(scores, dtype=np.float32)
    if sim.shape != (len(raw), len(tops)) or not 0 <= threshold <= 1:
        raise ValueError("Invalid similarity matrix or threshold")
    locks = locks or {}
    rows = [i for i,p in enumerate(raw) if p.page_id not in locks]
    occupied = {p.matched_page for p in locks.values()}
    cols = [j for j,p in enumerate(tops) if p.page_id not in occupied]
    def on_row(idx):
        if progress:
            progress('分配配对', idx + 1, len(rows), raw[rows[idx]])

    if one_to_one:
        pairs = hungarian(sim[np.ix_(rows, cols)], threshold, cancel_token, on_row=on_row)
        chosen = {rows[i]:cols[j] for i,j in pairs.items()}
    else:
        # Rust greedy deliberately permits reuse, including manually occupied columns.
        chosen = {}
        for idx, i in enumerate(rows):
            on_row(idx)
            valid = np.flatnonzero(np.isfinite(sim[i]) & (sim[i] >= np.float32(threshold)))
            if valid.size:
                chosen[i] = int(valid[sim[i,valid].argmax()])
    decisions = []
    for i, page in enumerate(raw):
        if progress:
            progress('算法匹配', i + 1, len(raw), page)
        decisions.append(_decision(page, tops, sim[i], chosen.get(i), locks.get(page.page_id), np.float32(threshold)))
    return tuple(decisions)


def simple_match(raw, tops, strategy, locks=None, *, progress=None):
    if strategy not in ("name", "order") or (raw and not tops):
        raise ValueError("Expected name/order and a nonempty candidate list")
    locks = locks or {}
    occupied = {lock.matched_page for lock in locks.values()}
    available = (p.page_id for p in tops if p.page_id not in occupied)
    names = {}
    for page in tops:
        stem, folder = name_key(page)
        names.setdefault(stem, []).append((folder, page.page_id))
    decisions = []
    for i, page in enumerate(raw):
        if progress:
            progress('名字匹配' if strategy == 'name' else '页数匹配', i + 1, len(raw), page)
        if page.page_id in locks:
            decisions.append(locks[page.page_id])
        elif strategy == "order":
            target = next(available, None)
            decisions.append(PairDecision.by_order(page.page_id, target, "按页序配对（无模型分数，待人工复核）"))
        else:
            stem, folder = name_key(page)
            pool = [(folder_id, pid) for folder_id, pid in names.get(stem, ()) if pid not in occupied]
            fallback = next((p for parent,p in pool if not parent or not folder), None)
            target = next((p for parent,p in pool if parent == folder), fallback)
            if target is not None:
                occupied.add(target)
            status = MatchStatus.CONFIRMED if target else MatchStatus.UNMATCHED
            reason = "按文件名匹配（忽略后缀）" if target else "未找到同名上层图"
            decisions.append(PairDecision.auto(page.page_id, target, None, status=status, reason=reason))
    return tuple(decisions)
