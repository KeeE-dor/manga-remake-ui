"""Undoable user choices keyed by source, relative path and crop, never row number."""
from dataclasses import asdict, replace

from ...domain.types import CropRegion, PageId, PairDecision, MatchStatus
from ...inference.device import emit_inference_log


class ManualPairs:
    def __init__(self):
        self._pins = {}
        self._undo = []

    def owners(self, target, decisions=()):
        all_pairs = {d.raw_page:d for d in decisions}
        all_pairs.update(self._pins)
        return tuple(raw for raw,d in all_pairs.items() if target is not None and d.matched_page == target)

    def _save(self, new):
        if new != self._pins:
            self._undo.append(self._pins)
            self._pins = new
            emit_inference_log("info", "manual_pairs_updated", locked=len(new))

    def pair(self, raw, target, *, decisions=(), reuse=False, transfer=False):
        if target is None or (transfer and reuse):
            raise ValueError("Specify one target and at most one occupancy policy")
        owners = set(self.owners(target, decisions)) - {raw}
        if owners and not (reuse or transfer):
            raise ValueError("Candidate already occupied. Confirm reuse or transfer")
        new = self._pins.copy()
        if transfer:
            for other in owners:
                new[other] = PairDecision.manual(other, None, MatchStatus.UNMATCHED, "人工移交")
        new[raw] = PairDecision.manual(raw, target, reason="人工锁定")
        self._save(new)

    def clear(self, raw, *, exclude=False):
        status = MatchStatus.REJECTED if exclude else MatchStatus.UNMATCHED
        cleared = PairDecision.manual(raw, None, status, "人工排除" if exclude else "人工解除")
        self._save({**self._pins, raw:replace(cleared, excluded=exclude)})

    def unlock(self, raw):
        self._save({k:v for k,v in self._pins.items() if k != raw})

    def swap(self, first, second, decisions):
        pairs = {d.raw_page:d for d in decisions}
        pairs.update(self._pins)
        a, b = pairs[first], pairs[second]
        if a.excluded or b.excluded:
            raise ValueError("Restore excluded pages before swapping")
        self._save({**self._pins, first:self._swapped(first, b), second:self._swapped(second, a)})

    @staticmethod
    def _swapped(raw, other):
        status = MatchStatus.CONFIRMED if other.matched_page else MatchStatus.UNMATCHED
        return PairDecision.manual(raw, other.matched_page, status, "人工换配")

    def undo(self):
        if not self._undo:
            return False
        self._pins = self._undo.pop()
        emit_inference_log("info", "manual_pairs_undone", locked=len(self._pins))
        return True

    def active(self, raw, tops):
        available = {p.page_id for p in tops}
        result = {}
        for p in raw:
            d = self._pins.get(p.page_id)
            if d is None:
                continue
            if d.matched_page and d.matched_page not in available:
                d = PairDecision.manual(p.page_id, None, MatchStatus.UNMATCHED, "锁定顶图缺失")
            result[p.page_id] = d
        return result

    def snapshot(self):
        return {"version": 1, "locks": [
            {"raw": asdict(d.raw_page), "top": asdict(d.matched_page) if d.matched_page else None,
             "excluded": d.excluded, "reason": d.reason} for d in self._pins.values()]}

    @classmethod
    def restore(cls, snapshot):
        if snapshot["version"] != 1:
            raise ValueError("Unsupported manual pair version")
        def page(row):
            return PageId(row["source_root_id"], row["relative_path"], CropRegion(row["region"]))
        instance = cls()
        for entry in snapshot["locks"]:
            raw = page(entry["raw"])
            target = page(entry["top"]) if entry["top"] else None
            if raw in instance._pins or (entry["excluded"] and target):
                raise ValueError("Inconsistent manual pair")
            status = MatchStatus.CONFIRMED if target else MatchStatus.UNMATCHED
            if entry["excluded"]:
                status = MatchStatus.REJECTED
            d = PairDecision.manual(raw, target, status, entry["reason"])
            instance._pins[raw] = replace(d, excluded=entry["excluded"])
        return instance


def changed_pages(before, after):
    def mapping(items):
        return {d.raw_page:(d.matched_page,d.excluded) for d in items}
    old, new = mapping(before), mapping(after)
    return {p for p in old.keys() | new.keys() if old.get(p) != new.get(p)}
