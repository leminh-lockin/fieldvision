import pandas as pd
import pytest

from fv.contact import LinkedCandidate, contact_steps, onsets, pair, score

FPS = 59.94


def frame_of_step(s):
    return (5.0 + 0.1 * s) * FPS + 1


LABELS = pd.DataFrame(
    {
        "nfl_player_id_1": [1, 1, 1, 1, 1, 3, 3, 5],
        "nfl_player_id_2": ["2", "2", "2", "2", "2", "4", "4", "G"],
        "step": [10, 11, 12, 20, 21, 30, 31, 15],
        "contact": [1, 1, 1, 1, 1, 0, 1, 1],
    }
)


def test_onsets_split_runs_and_skip_ground():
    sp = contact_steps(LABELS)
    assert set(sp) == {pair(1, 2), pair(3, 4)}
    assert onsets(sp) == [(10, ("1", "2")), (20, ("1", "2")), (31, ("3", "4"))]


def test_score_precision_recall_timing():
    sp = contact_steps(LABELS)
    cands = [
        LinkedCandidate(frame_of_step(10) + 6, pair(1, 2), 2.0),  # 100 ms late: TP, found
        LinkedCandidate(frame_of_step(11.5), pair(2, 1), 1.0),  # inside the run: TP
        LinkedCandidate(frame_of_step(31) - 3, pair(3, 4), 1.5),  # 50 ms early: found
        LinkedCandidate(frame_of_step(50), pair(1, 2), 1.0),  # no contact then: FP
        LinkedCandidate(frame_of_step(10), None, 3.0),  # unlinked track: FP
        LinkedCandidate(frame_of_step(10), pair(1, 9), 1.0),  # wrong pair: FP
    ]
    r = score(cands, sp, frame_of_step, tol_s=0.2, fps=FPS)
    assert r["n_candidates"] == 6 and r["true_positives"] == 3
    assert r["precision"] == pytest.approx(0.5)
    assert r["n_events"] == 3 and r["events_found"] == 2  # the step-20 run is missed
    assert r["n_candidates_unlinked"] == 1
    assert sorted(round(x) for x in r["timing_offset_ms"]) == [-50, 100]
