from agentrender.nvidia_selection import select_profiles


def row(label, ms, n=5):
    return dict(scene="room", label=label, n=n, test_ms=ms, ref_ms=100, speed=100 / ms,
                passes=dict(strict=n, balanced=n, relaxed=n), pixels_min=1, promoted=0,
                classifications={"Tier1_Strict1px": n})


def test_separate_workloads_and_reject_incomplete_batches():
    rows = [row("static_strict_1px_shm", 15), row("static_near_lossless_png", 20),
            row("batch_strict", 10, 16), row("batch_balanced", 9, 20),
            row("static_near_lossless_repeat", 1)]
    picks = {(r["task"], r["format"], r["tier"]): r["selected"] for r in select_profiles(rows)}
    assert picks["ue_batch4", "shm", "strict"] is None
    assert picks["ue_batch4", "shm", "balanced"]["test_ms"] == 9
    assert picks["ue_single", "shm", "strict"]["test_ms"] == 15
    assert picks["ue_single", "shm", "relaxed"] is None
    assert picks["ue_single", "png", "relaxed"]["test_ms"] == 20


def test_reject_missing_edit_or_any_failed_frame_and_allow_faster_balanced():
    rows = [row("balanced_mixed_64_shm", 10), row("relaxed_visible_32_shm", 12),
            row("balanced_visible_64_shm", 7), row("relaxed_visible_28_shm", 6),
            row("relaxed_visible_24_shm", 4)]
    rows[2]["pixels_min"] = 0
    rows[3]["passes"]["relaxed"] = 4
    rows[4]["classifications"] = {"FAIL": 1, "Tier3_HighSpeedAI": 4}
    strict, balanced, relaxed = select_profiles(rows)
    assert strict["selected"] is None
    assert balanced["selected"]["test_ms"] == relaxed["selected"]["test_ms"] == 10
