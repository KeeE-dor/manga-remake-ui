"""Mask protections must keep real edits on the same page, including tiny marks."""

import cv2
import numpy as np
import pytest

from manga_remake.layout.mask import compose_result
from manga_remake.layout.mask_review import MaskReview, contrast_unchanged
from manga_remake.layout.room_ink import room_changed_text_cover


def _screen():
    y, x = np.indices((200, 200))
    tone = (y // 2 + x // 2) % 2 == 0
    return tuple(np.where(tone, hi, lo).astype(np.uint8) for hi, lo in [(235, 18), (62, 22)])


def _compose(base, top, prior, mode=0, valid=None, raw=None):
    empty = [[], [], [], []]
    if valid is None:
        valid = np.ones_like(prior, bool)
    return compose_result(
        cv2.cvtColor(base, cv2.COLOR_GRAY2RGB),
        cv2.cvtColor(top, cv2.COLOR_GRAY2RGB),
        raw or empty,
        empty,
        prior,
        valid_bounds=valid,
        mask_coverage=mode,
    )


@pytest.mark.parametrize("mode", [0, 1])
@pytest.mark.parametrize("include_edit", [True, False])
def test_screen_suppression_and_empty_prior(mode, include_edit):
    b, t = _screen()
    for im in (b, t):
        cv2.line(im, (45, 50), (45, 140), 250, 14)
        cv2.line(im, (45, 50), (45, 140), 14, 6)
    prior = np.zeros_like(b)
    prior[40:150, 20:75] = 255
    if include_edit:
        b[45:140, 144:157] = 250
        t[90:105, 120:180] = 250
        prior[40:150, 115:185] = 255
    cover, _, _ = _compose(b, t, prior, mode)
    assert not cover[:, :90].any()
    if include_edit:
        assert cover[93:103, 125:175].all()


@pytest.mark.parametrize("gray", [0, 80, 127, 180, 252])
@pytest.mark.parametrize("reverse", [False, True])
def test_solid_fill_is_not_a_screen(gray, reverse):
    b, _ = _screen()
    t = np.full_like(b, gray)
    if reverse:
        b, t = t, b
    assert not contrast_unchanged((30, 90, 30, 90), b, t)


def test_no_layout_unconfirmed_prior_is_not_discarded():
    b = np.full((60, 60), 255, np.uint8)
    p = np.zeros_like(b)
    p[30:32, 45:47] = 255
    assert np.array_equal(_compose(b, b.copy(), p)[0], p)


def test_prior_at_invalid_border_does_not_include_padding():
    b, t = _screen()
    t[:, :50] = 255
    valid = np.ones_like(b, bool)
    valid[:, :50] = False
    prior = np.zeros_like(b)
    prior[40:130, 10:95] = 255
    assert not _compose(b, t, prior, valid=valid)[0].any()


def test_effect_density_uses_visible_area_only():
    b = np.full((180, 200), 252, np.uint8)
    t = b.copy()
    t[65:75, 106:116] = 10
    valid = np.zeros_like(b, bool)
    valid[:, 100:] = True
    effect = np.zeros_like(valid)
    effect[50:100, 0:120] = True
    # A separate edit prevents fallback to the CTD prior.
    t[90:110, 156:168] = 0
    prior = np.zeros_like(b)
    prior[88:113, 150:172] = 255
    cover, _, _ = _compose(b, t, prior, valid=valid, raw=[[], [effect], [], []])
    assert cover[66:74, 108:114].all() and not cover[:, :100].any()


def test_room_keeps_tiny_punctuation_and_rejects_shifted_decoration():
    b = np.full((140, 140), 252, np.uint8)
    t = b.copy()
    cv2.circle(b, (32, 36), 15, 12, 3)
    cv2.circle(t, (33, 36), 15, 12, 3)
    b[83:85, 87:89] = 14
    b[83, 87] = 252
    seed = b < 20
    seed[:70] = False
    ink = room_changed_text_cover(np.ones_like(seed), (0, 140, 0, 140), b, t, cv2.absdiff(b, t), seed, 2)
    assert ink[84, 88] and not ink[:60].any()


@pytest.mark.parametrize("invert", [False, True])
def test_island_review_does_not_drop_a_real_stroke(invert):
    b = np.full((160, 180), 250, np.uint8)
    for x in (25, 110):
        cv2.rectangle(b, (x, 20), (x + 38, 105), 10, 4)
    t = cv2.GaussianBlur(b, (3, 3), 0.7)
    t[55:59, 121:136] = 0
    if invert:
        b, t = 255 - b, 255 - t
    mask = np.zeros_like(b, bool)
    mask[12:115, 16:73] = mask[12:115, 101:158] = True
    text = mask.copy()
    zeros = np.zeros_like(mask)
    review = MaskReview(mask.copy(), zeros)
    review.protect(mask, text, zeros, b, t, ~zeros, 3)
    assert mask[56, 125] and text[56, 125]
    assert not mask[:, :80].any() and not text[:, :80].any()


def test_small_edit_on_shared_line_art_is_not_removed_from_empty_fallback():
    b = np.full((240, 240), 245, np.uint8)
    for x in (42, 90, 115):
        cv2.line(b, (x, 35), (x, 123), 20, 4)
    t = b.copy()
    t[75:80, 60:69] = 10
    box = (25, 135, 24, 130)
    assert not contrast_unchanged(box, b, t, check_strokes=True)


def test_narrow_border_dots_are_not_mistaken_for_white_strokes():
    from manga_remake.layout.mask_review import only_screen_dots

    y, x = np.indices((44, 20))
    b = np.where((x % 4 < 2) & (y % 4 < 2), 235, 18).astype(np.uint8)
    t = np.full_like(b, 38)
    interior = np.zeros_like(b, bool)
    interior[6:-6, 6:-6] = True
    assert only_screen_dots(b, t, interior & (b > 200))
    b[10:30, 8:11] = 250
    assert not only_screen_dots(b, t, interior & (b > 200))


def test_whole_room_and_invalid_pixels_are_not_pruned_as_small_islands():
    b = np.full((160, 180), 250, np.uint8)
    cv2.rectangle(b, (25, 20), (63, 105), 10, 4)
    region = np.zeros_like(b, bool)
    region[12:115, 16:73] = True
    zeros = np.zeros_like(region)
    review = MaskReview(region.copy(), zeros)
    for plain, valid in ((region, ~zeros), (zeros, ~region)):
        out = region.copy()
        assert review.protect(out, out.copy(), plain, b, b, valid, 3) == 0
        np.testing.assert_array_equal(out, region)


@pytest.mark.parametrize("gray", [130, 160, 180, 196])
@pytest.mark.parametrize("reverse", [False, True])
def test_clean_faint_hairline_and_punctuation_survive(gray, reverse):
    b = np.full((128, 128), 252, np.uint8)
    t = b.copy()
    b[35:65, 84] = gray
    b[80:82, 75:77] = gray
    if reverse:
        b, t = t, b
    empty = np.zeros_like(b, bool)
    ink = room_changed_text_cover(~empty, (0, 128, 0, 128), b, t, cv2.absdiff(b, t), empty, 4)
    assert ink[35:65, 84].all()
    assert ink[80:82, 75:77].all()


def test_faint_stipple_is_not_a_stroke():
    b = np.full((128, 128), 252, np.uint8)
    t = b.copy()
    b[35:90, 20:100] = np.random.default_rng(7).integers(196, 255, size=(55, 80), dtype=np.uint8)
    empty = np.zeros_like(b, bool)
    ink = room_changed_text_cover(~empty, (0, 128, 0, 128), b, t, cv2.absdiff(b, t), empty, 4)
    assert not ink.any()
