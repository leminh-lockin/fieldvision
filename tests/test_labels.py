import io

import numpy as np
import pandas as pd
import pytest

from fv.labels import (
    ColumnError,
    canonicalize,
    clean_boxes,
    find_column,
    game_key_from_name,
    game_keys,
    parse_yolo_lines,
    split_games,
    to_yolo_lines,
    width_summary,
)

# Headers copied from the real competition files.
IMAGE_LABELS = """image,label,left,width,top,height
57583_000082_Endzone_frame0001.jpg,Helmet,100,20,200,24
57583_000082_Endzone_frame0001.jpg,Helmet-Blurred,500,0,300,22
57502_000480_Endzone_frame0495.jpg,Helmet-Partial,1270,25,700,30
"""

VIDEO_LABELS = """gameKey,playID,view,video,frame,label,left,width,top,height,impact,impactType,confidence,visibility
57583,82,Endzone,57583_000082_Endzone.mp4,1,H23,640,30,360,32,,None,,
57583,82,Endzone,57583_000082_Endzone.mp4,1,V77,10,-4,10,20,,None,,
"""

# nfl-player-contact-detection/train_baseline_helmets.csv
CONTACT_HELMETS = """game_play,game_key,play_id,view,video,frame,nfl_player_id,player_label,left,width,top,height
58168_003392,58168,3392,Endzone,58168_003392_Endzone.mp4,0,44830,H23,1176,24,263,33
"""

# nfl-health-and-safety-helmet-assignment/train_labels.csv
ASSIGNMENT_LABELS = """video_frame,gameKey,playID,view,video,frame,label,left,width,top,height,isDefinitiveImpact,isSidelinePlayer
57502_000480_Endzone_1,57502,480,Endzone,57502_000480_Endzone.mp4,1,H23,600,22,250,25,False,False
"""


def csv(text: str) -> pd.DataFrame:
    return pd.read_csv(io.StringIO(text))


@pytest.mark.parametrize("text", [VIDEO_LABELS, CONTACT_HELMETS, ASSIGNMENT_LABELS])
def test_canonicalize_all_video_schemas(text):
    df = canonicalize(csv(text), ("video", "frame", "left", "top", "width", "height"))
    assert list(df.columns) == ["video", "frame", "left", "top", "width", "height"]
    assert len(df) >= 1


def test_missing_field_error_lists_present_columns():
    df = pd.DataFrame({"img": ["a.jpg"], "x1": [0], "y1": [0], "x2": [5], "y2": [5]})
    with pytest.raises(ColumnError) as e:
        find_column(df.columns, "left")
    msg = str(e.value)
    assert "'left'" in msg and "x1" in msg and "y2" in msg


def test_tracking_x_is_not_mistaken_for_box_left():
    # train_player_tracking.csv has x_position/y_position (yards), never box coordinates.
    df = pd.DataFrame({"x_position": [1.0], "y_position": [2.0], "x": [3.0]})
    assert find_column(df.columns, "left", required=False) is None


def test_game_key_sources():
    assert game_key_from_name("57583_000082_Endzone_frame0001.jpg") == "57583"
    assert game_key_from_name("images/57502_000480_Sideline_frame495.jpg") == "57502"
    with pytest.raises(ValueError):
        game_key_from_name("frame0001.jpg")
    assert game_keys(csv(VIDEO_LABELS), "video").tolist() == ["57583", "57583"]
    assert game_keys(csv(CONTACT_HELMETS), "video").tolist() == ["58168"]
    assert game_keys(csv(IMAGE_LABELS), "image").tolist() == ["57583", "57583", "57502"]
    # game_play only
    df = pd.DataFrame({"game_play": ["58168_003392"], "video": ["x.mp4"]})
    assert game_keys(df, "video").tolist() == ["58168"]


def test_clean_boxes_drops_degenerate_and_outside():
    boxes = pd.DataFrame(
        {
            "left": [10, 10, 10, np.nan, -50, 1275, 1279, -1.5, 100],
            "top": [10, 10, 10, 10, 10, 700, 10, 10, 715],
            "width": [20, 0, -3, 20, 20, 10, 2, 20, 10],
            "height": [20, 20, 20, 20, 20, 10, 20, 20, 6],
        }
    )
    kept, st = clean_boxes(boxes, 1280, 720)
    # ok, zero w, neg w, nan, far left, past right+bottom, 1px overshoot right,
    # 1.5px overshoot left (clipped), 1px overshoot bottom (clipped)
    assert st.dropped == {"degenerate": 3, "outside_frame": 2}
    assert st.kept == 4 == len(kept)
    assert (kept["left"] >= 0).all() and (kept["left"] + kept["width"] <= 1280).all()
    assert (kept["top"] + kept["height"] <= 720).all()
    assert (kept["width"] > 0).all() and (kept["height"] > 0).all()


def test_yolo_encoding_is_normalised_centre():
    boxes = pd.DataFrame({"left": [100.0], "top": [200.0], "width": [20.0], "height": [40.0]})
    (line,) = to_yolo_lines(boxes, 1000, 500)
    assert line == "0 0.110000 0.440000 0.020000 0.080000"
    ((c, x0, y0, x1, y1),) = parse_yolo_lines([line], 1000, 500)
    assert c == 0
    assert (x0, y0, x1, y1) == pytest.approx((100, 200, 120, 240))


def test_split_games_disjoint_deterministic_stratified():
    groups = {"video": [f"v{i}" for i in range(20)], "image_only": [f"i{i}" for i in range(30)]}
    a = split_games(groups, seed=1)
    assert a == split_games(groups, seed=1)
    assert set(a) == set(groups["video"]) | set(groups["image_only"])
    for stratum in groups.values():
        assert {a[g] for g in stratum} == {"train", "val", "test"}
    # a game in both strata is assigned once
    b = split_games({"video": ["g1", "g2", "g3"], "image_only": ["g1", "g4"]})
    assert set(b) == {"g1", "g2", "g3", "g4"}


def test_width_summary():
    s = width_summary([10, 15, 25, 30, 40])
    assert s["n"] == 5 and s["p50"] == 25 and s["frac_lt_20px"] == pytest.approx(0.4)
