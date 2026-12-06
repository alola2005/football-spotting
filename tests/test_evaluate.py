import sys
sys.path.insert(0, "src")

import numpy as np
from evaluate import (match_class, average_precision, evaluate_at,
                      trapezoid_mean, make_resolver)


def test_perfect():
    gt = {1: {("g", 1): [100, 500, 900]}}
    pred = {1: [(("g", 1), 100, 0.9), (("g", 1), 500, 0.8), (("g", 1), 900, 0.7)]}
    m, aps = evaluate_at(pred, gt, 1, tol=5)
    assert abs(m - 1.0) < 1e-9


def test_outside_tolerance_and_duplicates():
    gt = {1: {("g", 1): [100]}}
    pred = {1: [(("g", 1), 130, 0.9)]}
    m, _ = evaluate_at(pred, gt, 1, tol=5)
    assert m == 0.0
    preds = [(("g", 1), 100, 0.9), (("g", 1), 101, 0.8)]
    flags, n_gt = match_class(preds, gt[1], 5)
    assert flags.tolist() == [True, False]   # one ground-truth event matches once
    assert abs(average_precision(flags, n_gt) - 1.0) < 1e-9


def test_class_without_ground_truth_is_ignored():
    gt = {1: {("g", 1): [100]}}
    pred = {1: [(("g", 1), 100, 0.9)]}
    m, aps = evaluate_at(pred, gt, 2, tol=5)
    assert np.isnan(aps[2]) and abs(m - 1.0) < 1e-9


def test_trapezoid():
    assert abs(trapezoid_mean([1, 2, 3], [1.0, 1.0, 1.0]) - 1.0) < 1e-9


def test_resolver():
    g = "england_epl/2014-2015/2015-02-21 - 18-00 Chelsea 1 - 1 Burnley"
    r = make_resolver("snas", [g])
    win = "data\\videos-224p\\england_epl\\2014-2015\\2015-02-21 - 18-00 Chelsea 1 - 1 Burnley\\2_224p.mkv"
    assert r(win) == (g, 2)
    assert r(g, half=1) == (g, 1)
    assert r(g) is None                       # a bare game id has no half
    assert r("somewhere/else.mkv") is None
    h = "england_efl/2019-2020/2019-10-01 - Reading - Fulham"
    r2 = make_resolver("snbas", [h])
    assert r2("data/snbas/extracted/" + h + "/224p.mp4") == (h, 1)