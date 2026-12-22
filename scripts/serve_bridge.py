"""Serve an XLerobot policy as a bridge Query source (bridge protocol v1, `bridge/docs/PROTOCOL.md`).

The robot-side bridge runtime connects to this server directly; no relay in between. The observation arrives as an
ordered state vector plus named camera images, already resized on the robot to the sizes declared in our hello, and
is mapped by position onto the keys the training repack transform produces (`observation/state`,
`observation/images/<camera>`), so no inference-only repack transform is needed.

    uv run scripts/serve_bridge.py --config pi05_xlerobot_lora --dir checkpoints/pi05_xlerobot_lora/exp/20000 --rtc
"""

import dataclasses
import logging

import numpy as np
import tyro

from bridge.protocol import Pattern, Query, Rtc, SourceHello
from bridge.source import run_query
from openpi.models import rtc as _rtc
from openpi.policies import policy as _policy
from openpi.policies import policy_config as _policy_config
from openpi.policies import xlerobot_policy
from openpi.training import config as _config


@dataclasses.dataclass
class Args:
    # Training config name (e.g. "pi05_xlerobot_lora").
    config: str
    # Checkpoint directory (e.g. "checkpoints/pi05_xlerobot_lora/exp/20000").
    dir: str
    port: int = 8000
    # Used when a query carries no prompt (the robot sends the episode's task as prompt).
    default_prompt: str | None = None
    # Accept Real-Time Chunking requests from the robot.
    rtc: bool = False
    rtc_config: _rtc.RTCConfig = dataclasses.field(default_factory=_rtc.RTCConfig)
    # Square size the robot resizes (with padding) every camera image to before sending it.
    image_size: int = 224
    # Run local inference before opening the port. Disable only for cold-start measurements.
    warmup: bool = True


def to_openpi_obs(query: Query) -> dict:
    """Map a bridge query onto the inputs of `Policy.infer` for policies trained on bridge-recorded datasets."""
    obs = {
        "observation/state": np.array(query.state),  # decoded arrays are read-only; transforms may write
        **{f"observation/images/{name}": image for name, image in query.images.items()},
    }
    if query.prompt is not None:
        obs["prompt"] = query.prompt
    if query.rtc is not None:
        obs["rtc"] = {"prev_actions": query.rtc.prev_actions, "inference_delay": query.rtc.delay}
    return obs


def make_hello(args: Args, horizon: int) -> SourceHello:
    return SourceHello(
        pattern=Pattern.QUERY,
        embodiment="xlerobot",
        action_names=xlerobot_policy.JOINTS,
        horizon=horizon,
        state_names=xlerobot_policy.JOINTS,
        cameras={name: (args.image_size, args.image_size) for name in xlerobot_policy.CAMERAS},
        rtc=args.rtc,
        info={"config": args.config, "checkpoint": args.dir},
    )


def make_warmup_queries(hello: SourceHello) -> tuple[Query, ...]:
    """Exercise the first query, a refill and another first query using the advertised XLerobot input sizes."""
    first = Query(
        state=np.zeros(len(hello.state_names), dtype=np.float32),
        images={name: np.zeros((*size, 3), dtype=np.uint8) for name, size in hello.cameras.items()},
        prompt="Pick up the object",
    )
    refill = first
    if hello.rtc:
        prefix = np.zeros((1, len(hello.action_names)), dtype=np.float32)
        refill = dataclasses.replace(first, rtc=Rtc(prefix, delay=1))
    return first, refill, first


def make_infer(policy: _policy.Policy):
    def infer(query: Query) -> np.ndarray:
        return np.asarray(policy.infer(to_openpi_obs(query))["actions"], dtype=np.float32)

    return infer


def main(args: Args) -> None:
    train_config = _config.get_config(args.config)
    policy = _policy_config.create_trained_policy(
        train_config,
        args.dir,
        default_prompt=args.default_prompt,
        rtc_config=args.rtc_config if args.rtc else None,
    )
    hello = make_hello(args, train_config.model.action_horizon)
    warmup = make_warmup_queries(hello) if args.warmup else ()
    run_query(make_infer(policy), hello, port=args.port, warmup=warmup)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(tyro.cli(Args))
