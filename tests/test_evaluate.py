import numpy as np
import pytest

from fv.evaluate import Accumulator, iou_matrix, match


def test_iou_matrix():
    a = np.array([[0, 0, 10, 10]], float)
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]], float)
    assert iou_matrix(a, b)[0] == pytest.approx([1.0, 50 / 150, 0.0])


def test_match_one_prediction_per_gt_highest_score_first():
    gt = np.array([[0, 0, 10, 10]], float)
    pred = np.array([[0, 0, 10, 10], [1, 0, 11, 10]], float)
    assert match(gt, pred, np.array([0.3, 0.9]), 0.5).tolist() == [0.9]


def test_threshold_prefix_equals_rematching():
    rng = np.random.default_rng(0)
    for _ in range(50):
        gt = rng.uniform(0, 100, (6, 2))
        gt = np.hstack([gt, gt + rng.uniform(5, 20, (6, 2))])
        pred = gt[rng.integers(0, 6, 8)] + rng.normal(0, 3, (8, 4))
        scores = rng.uniform(0, 1, 8)
        full = match(gt, pred, scores, 0.5)
        for t in (0.2, 0.5, 0.8):
            keep = scores >= t
            sub = match(gt, pred[keep], scores[keep], 0.5)
            assert ((full >= t) == (sub >= 0)).all()


def test_accumulator_recall_by_width():
    acc = Accumulator(iou_thr=0.5)
    gt = np.array([[0, 0, 10, 10], [50, 50, 80, 80], [100, 100, 200, 200]], float)  # w 10, 30, 100
    pred = np.array([[50, 50, 80, 80], [100, 100, 200, 200], [300, 300, 310, 310]], float)
    acc.add(gt, pred, np.array([0.9, 0.4, 0.95]))
    acc.add(np.zeros((0, 4)), np.zeros((0, 4)), np.zeros(0))  # empty image
    r = acc.at(0.5)
    assert r["n_gt"] == 3 and r["tp"] == 1 and r["n_pred"] == 2
    assert r["recall"] == pytest.approx(1 / 3) and r["precision"] == pytest.approx(0.5)
    bw = r["by_width"]
    assert (bw["<20"]["n_gt"], bw["<20"]["recall"]) == (1, 0.0)
    assert (bw["20-40"]["n_gt"], bw["20-40"]["recall"]) == (1, 1.0)
    assert (bw[">80"]["n_gt"], bw[">80"]["recall"]) == (1, 0.0)
    # precision is bucketed by PREDICTED width: at conf 0.5 the kept predictions are the
    # 30 px TP and the 10 px false positive
    assert (bw["20-40"]["n_pred"], bw["20-40"]["precision"]) == (1, 1.0)
    assert (bw["<20"]["n_pred"], bw["<20"]["precision"]) == (1, 0.0)
    assert r["by_width"][">30"]["n_gt"] == 1  # exactly 30 px is not ">30"
    assert acc.at(0.3)["by_width"][">80"]["recall"] == 1.0
    assert np.isnan(acc.at(0.5)["by_width"]["40-80"]["recall"])
