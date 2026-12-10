"""契约测试：Observation / Action 必须 JSON 往返无损，录制回放依赖它。"""

from elona.models import Action, Hit, Observation, Word


def test_observation_roundtrip():
    obs = Observation(
        phase="map",
        viewport=(0, 0, 1920, 1080),
        hits={"world_map": [Hit("world_map", 0.93, (10, 20, 40, 60), (18, 44))]},
        words=[Word("地宫", (100, 200, 160, 220), 0.88)],
        flags={"starred": True},
        unreadable=["hud"],
        ts=1.5,
    )
    again = Observation.from_dict(obs.to_dict())
    assert again.to_dict() == obs.to_dict()


def test_hit_anchor_center():
    assert Hit("x", 1.0, (100, 100, 200, 200)).center == (150, 150)
    assert Hit("x", 1.0, (100, 100, 200, 200), (18, 44)).center == (118, 144)


def test_action_roundtrip_and_guard():
    a = Action("tap", point=(800, 450), note="选地宫")
    assert Action.from_dict(a.to_dict()) == a
    try:
        Action("click")
    except ValueError:
        pass
    else:
        raise AssertionError("非法动作应被拒绝")
