"""The drive report on the project site (website/report.py)."""

from website.report import drive_report


def rows(states, wheel=70.0, speed=30.0):
    return [{"time": f"{i / 10:.1f}", "state": s, "wheel": str(wheel), "speed": str(speed)} for i, s in enumerate(states)]


def test_clean_drive_scores_high_and_says_what_went_well():
    summary = {"lost_percent": 0, "fps": 25, "mean_delay_ms": 120, "violations": 0, "duration_s": 10}
    r = drive_report(rows(["drive"] * 100), summary)
    assert r["score"] >= 75 and r["level"] == "good" and r["good"] and not r["lessons"]


def test_losses_are_reported_with_side_and_moment():
    states = ["drive"] * 20 + ["search"] * 30 + ["drive"] * 20 + ["search"] * 10 + ["stop"] * 5
    summary = {"lost_percent": 47, "fps": 22, "mean_delay_ms": 200, "violations": 0, "duration_s": 8.5}
    r = drive_report(rows(states), summary, previous={"lost_percent": 30, "mean_delay_ms": 200})
    assert r["score"] < 50
    assert any("right turns" in t for t in r["lessons"])               # wheel 70 = turning right
    assert any("gave up" in t for t in r["lessons"])                    # the second loss ended in a stop
    assert r["moments"][0]["t"] == 2.0                                  # the longest loss first
    assert r["vs_previous"][0]["text"].startswith("line lost %") and r["vs_previous"][0]["level"] == "bad"


def test_manual_drive_has_no_score():
    r = drive_report([{"time": "0", "steer_byte": "128", "throttle_byte": "150"}], {"duration_s": 1})
    assert r["score"] is None and "Manual" in r["verdict"]
