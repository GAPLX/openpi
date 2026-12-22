import asyncio
import threading

import numpy as np

from bridge.protocol import Embodiment, Query, Result, RobotHello, Rtc, connect
from bridge.source import serve_query
from openpi.policies import xlerobot_policy
from scripts import serve_bridge

H = 15


def make_query(rtc: bool = True) -> Query:
    return Query(
        state=np.arange(12, dtype=np.float32),
        images={cam: np.full((224, 224, 3), i, dtype=np.uint8) for i, cam in enumerate(xlerobot_policy.CAMERAS)},
        prompt="pick",
        rtc=Rtc(np.ones((4, 12), dtype=np.float32), 3) if rtc else None,
    )


def test_to_openpi_obs():
    obs = serve_bridge.to_openpi_obs(make_query())
    np.testing.assert_array_equal(obs["observation/state"], np.arange(12))
    assert obs["observation/state"].flags.writeable
    for i, cam in enumerate(xlerobot_policy.CAMERAS):
        assert obs[f"observation/images/{cam}"][0, 0, 0] == i
    assert obs["prompt"] == "pick"
    assert obs["rtc"]["inference_delay"] == 3 and obs["rtc"]["prev_actions"].shape == (4, 12)
    obs = serve_bridge.to_openpi_obs(Query(make_query().state, make_query().images))
    assert "prompt" not in obs and "rtc" not in obs


def test_obs_feeds_xlerobot_inputs():
    """The mapped observation is what the data transforms expect (the training repack output)."""
    obs = serve_bridge.to_openpi_obs(make_query(rtc=False))
    inputs = xlerobot_policy.XlerobotInputs(model_type=None)(obs)
    assert inputs["state"].shape == (14,) and set(inputs["image"]) == {
        "base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"
    }


class FakePolicy:
    def __init__(self):
        self.obs = []

    def infer(self, obs):
        self.obs.append(obs)
        return {"actions": np.ones((H, 12)), "policy_timing": {"infer_ms": 1.0}}  # float64, like openpi outputs


def test_startup_warmup(monkeypatch):
    policy = FakePolicy()
    monkeypatch.setattr(serve_bridge._policy_config, "create_trained_policy", lambda *args, **kwargs: policy)
    calls = []

    def run(infer, hello, *, port, warmup):
        calls.append(warmup)
        for query in warmup:
            infer(query)

    monkeypatch.setattr(serve_bridge, "run_query", run)
    args = serve_bridge.Args(config="pi0_xlerobot_lora", dir="unused", rtc=True, image_size=192)
    serve_bridge.main(args)
    first, refill, last = policy.obs
    assert first["prompt"] and "rtc" not in first and "rtc" not in last
    assert first["observation/state"].shape == (12,)
    for camera in xlerobot_policy.CAMERAS:
        image = first[f"observation/images/{camera}"]
        assert image.shape == (192, 192, 3) and image.dtype == np.uint8
    assert refill["rtc"]["prev_actions"].shape == (1, 12)
    args.rtc = False
    serve_bridge.main(args)
    assert all(query.rtc is None for query in calls[-1])
    args.warmup = False
    serve_bridge.main(args)
    assert not calls[-1]


def test_end_to_end_over_the_bridge_protocol():
    args = serve_bridge.Args(config="unused", dir="unused", rtc=True)
    hello = serve_bridge.make_hello(args, H)
    policy = FakePolicy()
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    cm = serve_query(serve_bridge.make_infer(policy), hello, "127.0.0.1", 0)
    server = asyncio.run_coroutine_threadsafe(cm.__aenter__(), loop).result(5)
    try:
        port = server.sockets[0].getsockname()[1]
        embodiment = Embodiment(
            "xlerobot", xlerobot_policy.JOINTS, xlerobot_policy.JOINTS,
            {cam: (480, 640) for cam in xlerobot_policy.CAMERAS}, 15.0,
        )
        with connect(f"ws://127.0.0.1:{port}", RobotHello(embodiment)) as conn:
            seq = conn.send(make_query())
            result = conn.recv(5).message
        assert isinstance(result, Result) and result.query_seq == seq
        assert result.actions.dtype == np.float32 and result.actions.shape == (H, 12)
        assert policy.obs[0]["rtc"]["inference_delay"] == 3
    finally:
        asyncio.run_coroutine_threadsafe(cm.__aexit__(None, None, None), loop).result(5)
        loop.call_soon_threadsafe(loop.stop)
        thread.join(5)
