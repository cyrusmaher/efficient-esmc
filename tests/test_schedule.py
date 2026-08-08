import math

import pytest

from schedule import lr_at, lr_multiplier


def test_cosine_schedule_matches_legacy_shape():
    assert lr_multiplier(0, 10, 100, schedule="cosine") == pytest.approx(0.1)
    assert lr_multiplier(9, 10, 100, schedule="cosine") == pytest.approx(1.0)
    assert lr_multiplier(100, 10, 100, schedule="cosine", min_frac=0.1) == pytest.approx(0.1)


def test_wsd_holds_peak_until_decay_window():
    assert lr_multiplier(10, 10, 100, schedule="wsd", decay_frac=0.1) == pytest.approx(1.0)
    assert lr_multiplier(89, 10, 100, schedule="wsd", decay_frac=0.1) == pytest.approx(1.0)
    mid = lr_multiplier(95, 10, 100, schedule="wsd", decay_frac=0.1, min_frac=0.1)
    assert 0.1 < mid < 1.0
    assert lr_multiplier(100, 10, 100, schedule="wsd", decay_frac=0.1) == pytest.approx(0.1)


def test_lr_at_scales_peak_lr():
    mult = lr_multiplier(50, 10, 100, schedule="cosine")
    assert lr_at(50, 3e-4, 10, 100, schedule="cosine") == pytest.approx(3e-4 * mult)


def test_invalid_schedule_raises():
    with pytest.raises(ValueError):
        lr_multiplier(0, 10, 100, schedule="bad")
    with pytest.raises(ValueError):
        lr_multiplier(0, 10, 100, min_frac=math.nan)
