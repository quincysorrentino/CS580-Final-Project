from picking import Part, Tracker, deadline, exit_time, greedy, intercept, reach_half_x


def det(t, cls, x, y):
    return {"t": t, "class": cls, "conf": 0.9, "x": x, "y": y}


def test_prediction_moves_with_belt():
    assert Part(0, "cat", -1.0, 0.0, 0.0).at(10.0) == (0.0, 0.0)


def test_repeat_detections_merge_into_one_part():
    tr = Tracker()
    tr.update(det(0.0, "cat", -1.0, 0.0))
    tr.update(det(0.064, "cat", -0.993, 0.002))
    assert len(tr.parts) == 1
    assert tr.parts[0].t == 0.064


def test_other_class_or_far_detection_is_new_part():
    tr = Tracker()
    tr.update(det(0.0, "cat", -1.0, 0.0))
    tr.update(det(0.0, "clock", -1.0, 0.0))
    tr.update(det(0.0, "cat", -1.3, 0.0))
    assert len(tr.parts) == 3


def test_reach_narrows_on_far_side_of_belt():
    assert reach_half_x(0.0) == 0.40
    assert reach_half_x(0.10) == 0.25
    assert reach_half_x(-0.10) > reach_half_x(0.0)


def test_exit_time():
    assert abs(exit_time(Part(0, "cat", -1.0, 0.0, 0.0)) - 14.0) < 1e-9


def test_intercept_waits_for_part_to_enter_reach():
    t_pick, (x, _) = intercept(Part(0, "cat", -1.0, 0.0, 0.0), (0.0, 0.0), now=0.0)
    assert abs(t_pick - 6.0) < 0.06
    assert abs(x + 0.4) < 0.01


def test_intercept_none_when_pick_cannot_finish_before_exit():
    assert intercept(Part(0, "cat", -1.0, 0.0, 0.0), (0.0, 0.0), now=13.0) is None


def test_intercept_accounts_for_arm_travel_time():
    t_pick, _ = intercept(Part(0, "cat", 0.0, 0.0, 0.0), (0.0, -0.5), now=0.0)
    assert t_pick >= 1.0


def test_prune_returns_unpickable_parts():
    tr = Tracker()
    tr.update(det(0.0, "cat", -1.0, 0.0))
    tr.update(det(0.0, "clock", 0.3, 0.0))
    missed = tr.prune(now=0.0)
    assert [p.cls for p in missed] == ["clock"]
    assert [p.cls for p in tr.parts] == ["cat"]


def test_strategies_disagree_when_nearest_part_is_not_most_urgent():
    near_but_safe = Part(0, "cat", 0.0, -0.10, 0.0)
    far_side_urgent = Part(1, "clock", -0.10, 0.10, 0.0)
    parts = [near_but_safe, far_side_urgent]
    gripper = (0.0, -0.10)
    assert greedy(parts, gripper, 0.0)[0] is near_but_safe
    assert deadline(parts, gripper, 0.0)[0] is far_side_urgent


def test_strategies_skip_infeasible_parts():
    gone = Part(0, "cat", 0.39, 0.0, 0.0)
    assert greedy([gone], (0.39, 0.0), 0.0) is None
    assert deadline([gone], (0.39, 0.0), 0.0) is None


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("all picking tests passed")
