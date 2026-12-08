"""Serve the Astribot multitask DiT checkpoint using OpenPI's websocket protocol.

Drop-in for `serve_fineart.py`: same robot client, dashboard, cameras and state. Differences:

- No planner. The prompt is one of the six training subtask captions (or its index 0-5), given with or
  without the dashboard's `/subtask ` prefix. Anything else is rejected with the list of valid prompts.
- The DiT conditions on two observations, t-1 and t (`n_obs_steps=2`, one 30 Hz frame apart). The server
  asks the OpenPI client for that history in its metadata (2 frames, stride 1, on the executed-tick
  clock, so inference pauses don't count). A single frame is also accepted and then fills both slots,
  as LeRobot pads at an episode start.
- Retiming. The robot client rejects any arm target more than 0.15 rad from the measured joints, or more
  than 0.05 rad from the previous target. The measured pose followed by the chunk is one joint-space path;
  every segment that moves an arm joint more than `--max-step-rad` in one 30 Hz tick is split into equal
  smaller steps. The robot passes through the same joint positions (so the same end-effector path), only
  slower; segments within the limit keep their timing. A slowed chunk can return up to
  `--max-chunk-ticks` targets; anything past that is dropped and re-planned from the next observation.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

CAMERAS = {
    "observation/image": "observation.images.cam_head",
    "observation/left_wrist_image": "observation.images.cam_left_wrist",
    "observation/right_wrist_image": "observation.images.cam_right_wrist",
}
STATE = "observation/state"
# The training prompts (Kronze157/Gen_Astri_serving meta/subtasks.json, task_index = subtask_index).
SUBTASKS = (
    "left hand: move to the tray and close around the nearest cup",
    "left hand: put the cup down between the tray and the kettle, then withdraw",
    "right hand: take hold of the kettle by its handle",
    "right hand: pour into the cup, then return the kettle upright",
    "right hand: place the kettle back and move the hand away",
    "right hand: take the filled cup off the table",
)
N_OBS = 2
ARM = slice(0, 14)  # the guarded joints; grippers (14, 15) are interpolated along without limiting the speed


def retime(start: np.ndarray, actions: np.ndarray, max_step: float, max_ticks: int) -> tuple[np.ndarray, int]:
    """Slow the path start -> actions[0] -> ... so no arm joint moves more than `max_step` per tick.

    Returns the retimed targets (at most `max_ticks`, ending on the path) and how many segments were split.
    Each segment of length d becomes ceil(d / max_step) equal steps along the same straight joint-space line.
    """
    points = np.vstack([start[None], actions]).astype(np.float64)
    deltas = np.abs(np.diff(points[:, ARM], axis=0)).max(axis=1)
    ticks = np.maximum(1, np.ceil(deltas / max_step - 1e-9).astype(int))
    out = []
    for i, n in enumerate(ticks):
        for k in range(1, n + 1):
            out.append(points[i] + (points[i + 1] - points[i]) * (k / n))
            if len(out) == max_ticks:
                return np.asarray(out, dtype=np.float32), int((ticks > 1).sum())
    return np.asarray(out, dtype=np.float32), int((ticks > 1).sum())


def checkpoint_dir(path: Path) -> Path:
    """Resolve a model, step, or run directory to the saved pretrained model."""
    path = path.expanduser().resolve()
    for candidate in (path, path / "pretrained_model", path / "checkpoints" / "last" / "pretrained_model"):
        if (candidate / "config.json").is_file() and (candidate / "model.safetensors").is_file():
            return candidate
    raise ValueError(f"No exported multitask DiT model under {path}")


def _key(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().rstrip(".").lower()


def resolve_subtask(prompt: Any) -> str:
    """Map a dashboard prompt to the exact training caption."""
    if not isinstance(prompt, str) or len(prompt) > 4096:
        raise ValueError("Expected a prompt of at most 4096 characters.")
    text = prompt.strip()
    text = text.removeprefix("/subtask").strip() if text.startswith("/subtask") else text
    if text.isdigit() and int(text) < len(SUBTASKS):
        return SUBTASKS[int(text)]
    for caption in SUBTASKS:
        if _key(text) == _key(caption):
            return caption
    options = "; ".join(f"{i}: {s}" for i, s in enumerate(SUBTASKS))
    raise ValueError(f"Unknown subtask {prompt!r}. This DiT knows only its training subtasks: {options}")


def validate_image(value: Any) -> np.ndarray:
    """Require HWC (or THWC clip) uint8 RGB, as Astribot's OpenPI clients send."""
    image = np.asarray(value)
    if image.ndim not in (3, 4) or image.shape[-1] != 3 or not image.size or image.dtype != np.uint8:
        raise ValueError("Astribot cameras must send nonempty HWC (or THWC) uint8 RGB images.")
    return image


def frames(value: np.ndarray, frame_ndim: int) -> list[np.ndarray]:
    """Split a history (oldest first) into its last N_OBS frames; a single frame becomes a list of one."""
    if value.ndim == frame_ndim:
        return [value]
    if value.ndim != frame_ndim + 1 or len(value) == 0:
        raise ValueError(f"Expected a frame or a history of frames, got shape {value.shape}.")
    return list(value[-N_OBS:])


class DiTRunner:
    """The policy with its saved processors, fed an explicit observation history per request."""

    def __init__(self, path: Path, device: str, num_inference_steps: int | None) -> None:
        """Load the checkpoint, its processors, and check it matches the Astribot contract."""
        import torch

        import lerobot.policies.multi_task_dit.processor_multi_task_dit  # noqa: F401  (registers its steps)
        from lerobot.configs import PreTrainedConfig
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.multi_task_dit.modeling_multi_task_dit import MultiTaskDiTPolicy

        if torch.device(device).type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Run on a GPU or use --device cpu for a smoke test.")
        config = PreTrainedConfig.from_pretrained(path, cli_overrides=[f"--device={device}"])
        if config.type != "multi_task_dit" or config.n_obs_steps != N_OBS:
            raise ValueError(f"Expected a multi_task_dit checkpoint with n_obs_steps={N_OBS}.")
        if config.action_feature.shape != (16,) or config.robot_state_feature.shape != (16,):
            raise ValueError("Expected the 16-D Astribot state and action.")
        if set(config.image_features) != set(CAMERAS.values()):
            raise ValueError(
                f"Expected cameras {sorted(CAMERAS.values())}, got {sorted(config.image_features)}."
            )
        if num_inference_steps is not None:
            config.num_inference_steps = num_inference_steps
        self.config = config
        self.device = device
        self.pre, self.post = make_pre_post_processors(
            config, pretrained_path=path, preprocessor_overrides={"device_processor": {"device": device}}
        )
        self.policy = MultiTaskDiTPolicy.from_pretrained(path, config=config, strict=True).to(device).eval()
        self.image_hw = {name: tuple(config.input_features[name].shape[1:]) for name in CAMERAS.values()}

    def predict(self, history: list[dict[str, np.ndarray]], subtask: str) -> np.ndarray:
        """Absolute 16-D targets, (n_action_steps, 16), for observations ordered oldest -> current."""
        import cv2
        import torch

        from lerobot.policies.utils import populate_queues
        from lerobot.utils.constants import ACTION

        self.policy.reset()
        batch = None
        for frame in history[-N_OBS:]:
            obs: dict[str, Any] = {
                "observation.state": torch.from_numpy(frame["observation.state"]),
                "task": subtask,
            }
            for name, (height, width) in self.image_hw.items():
                image = frame[name]
                if image.shape[:2] != (height, width):
                    image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
                obs[name] = torch.from_numpy(image).permute(2, 0, 1).float().div_(255.0)
            prepared = self.pre(obs)
            prepared.pop(ACTION, None)  # as select_action does: the action queue is not an input
            batch = self.policy._prepare_batch(prepared)
            # The first push fills every slot with copies, like LeRobot's episode-start padding.
            self.policy._queues = populate_queues(self.policy._queues, batch)
        with torch.inference_mode():
            actions = self.policy.predict_action_chunk(batch)  # (1, n_action_steps, 16), normalized
            actions = self.post(actions)
        return actions[0].float().cpu().numpy()


class AstribotPolicy:
    """Adapt OpenPI observations to the DiT, or to a mock hold policy."""

    def __init__(
        self,
        runner: DiTRunner | None,
        version: str,
        horizon: int,
        max_step: float | None = 0.03,
        max_ticks: int = 72,
    ) -> None:
        """Bind a loaded policy (None for the mock), the policy steps per request and the retiming limits."""
        self.runner = runner
        self.version = version
        self.horizon = horizon
        self.max_step = max_step  # None disables retiming
        self.max_ticks = max_ticks

    def infer(self, obs: dict[str, Any]) -> dict[str, Any]:
        """Return absolute joint targets for one (history of) observation(s)."""
        states = frames(np.asarray(obs[STATE], dtype=np.float32), 1)
        if any(s.shape != (16,) or not np.isfinite(s).all() for s in states):
            raise ValueError("Astribot state must contain 16 finite values.")
        cams = {name: frames(validate_image(obs[source]), 3) for source, name in CAMERAS.items()}
        n = len(states)
        if any(len(c) != n for c in cams.values()):
            raise ValueError("The state and camera histories differ in length.")
        # OpenPI's RL client warms up with an empty prompt; any caption exercises the same graph.
        prompt = obs.get("prompt", "")
        subtask = resolve_subtask(prompt) if str(prompt).strip() else SUBTASKS[0]
        if self.runner is None:
            return {
                "actions": np.repeat(states[-1][None], self.horizon, axis=0),
                "policy_version": self.version,
                "subtask": subtask,
            }
        history = [
            {"observation.state": states[i], **{name: cams[name][i] for name in cams}} for i in range(n)
        ]
        start = time.perf_counter()
        actions = self.runner.predict(history, subtask)[: self.horizon]
        policy_ms = (time.perf_counter() - start) * 1000
        current = states[-1]
        first_jump = float(np.abs(actions[0, ARM] - current[ARM]).max())
        slowed = 0
        if self.max_step is not None:
            actions, slowed = retime(current, actions, self.max_step, self.max_ticks)
        logging.info(
            "Subtask %r, %d obs frame(s), %.0f ms; first target %.3f rad from measured; %s",
            subtask,
            n,
            policy_ms,
            first_jump,
            f"slowed {slowed} segment(s): {self.horizon} -> {len(actions)} ticks"
            if slowed
            else f"{len(actions)} ticks, not slowed",
        )
        return {
            "actions": actions,
            "policy_version": self.version,
            "subtask": subtask,
            "slowed_segments": slowed,
        }


def main() -> None:
    """Run the WebSocket server or a one-shot inference smoke test."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--checkpoint", type=Path)
    mode.add_argument("--mock", action="store_true", help="Echo the measured state for the mock robot")
    parser.add_argument("--openpi-root", type=Path, help="OpenPI checkout used for websocket serving")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--exec-horizon", type=int, default=24, help="Targets per request (at most 24, as trained)"
    )
    parser.add_argument(
        "--num-inference-steps", type=int, help="DDPM denoising steps (default: the 100 it was trained with)"
    )
    parser.add_argument(
        "--max-step-rad",
        type=float,
        default=0.03,
        help="Largest arm-joint move per 30 Hz tick; faster parts of a chunk are slowed along the same path "
        "(the robot client rejects > 0.05 rad jumps and > 0.15 rad from measured). 0 disables retiming",
    )
    parser.add_argument(
        "--max-chunk-ticks", type=int, default=72, help="Most targets a slowed chunk returns (72 = 2.4 s)"
    )
    parser.add_argument("--smoke", action="store_true", help="Check synthetic observations and exit")
    parser.add_argument("--prompt", default="0", help="Subtask used with --smoke (caption or index)")
    args = parser.parse_args()
    if not args.smoke and args.openpi_root is None:
        parser.error("--openpi-root is required to serve websockets")
    if args.max_step_rad < 0 or args.max_chunk_ticks < args.exec_horizon:
        parser.error("--max-step-rad must be >= 0 and --max-chunk-ticks >= --exec-horizon")
    max_step = args.max_step_rad or None
    # The client keeps at most `exec_horizon` targets of a response, so advertise the longest slowed chunk.
    served_horizon = args.max_chunk_ticks if max_step else args.exec_horizon

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    runner = None
    version = "mock-hold"
    if args.checkpoint is not None:
        path = checkpoint_dir(args.checkpoint)
        logging.info("Loading %s", path)
        runner = DiTRunner(path, args.device, args.num_inference_steps)
        if not 1 <= args.exec_horizon <= runner.config.n_action_steps:
            parser.error(f"--exec-horizon must be between 1 and {runner.config.n_action_steps}")
        version = "/".join(path.parts[-2:])
    policy = AstribotPolicy(runner, version, args.exec_horizon, max_step, args.max_chunk_ticks)
    logging.info("Prompts: %s", "; ".join(f"{i}: {s}" for i, s in enumerate(SUBTASKS)))

    if args.smoke:
        rng = np.random.default_rng(0)
        single = {name: rng.integers(0, 256, (360, 640, 3), dtype=np.uint8) for name in CAMERAS}
        clip = {name: np.stack([image, image]) for name, image in single.items()}
        results = []
        for label, obs in (
            ("single frame", {**single, STATE: np.zeros(16, np.float32)}),
            ("2-frame history", {**clip, STATE: np.zeros((2, 16), np.float32)}),
        ):
            for _ in range(2):  # the second call is the warm timing
                start = time.perf_counter()
                response = policy.infer({**obs, "prompt": f"/subtask {args.prompt}"})
                seconds = time.perf_counter() - start
            actions = response.pop("actions")
            if (
                not args.exec_horizon <= len(actions) <= served_horizon
                or actions.shape[1:] != (16,)
                or not np.isfinite(actions).all()
            ):
                raise RuntimeError(
                    f"Expected {args.exec_horizon}-{served_horizon} finite 16-D targets, got {actions.shape}."
                )
            results.append(
                {"input": label, **response, "shape": list(actions.shape), "seconds": round(seconds, 3)}
            )
        print(json.dumps(results, indent=1))
        return

    root = args.openpi_root.resolve()
    sys.path[:0] = [str(root / "src"), str(root / "packages/openpi-client/src")]
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer

    metadata = {
        "policy_version": version,
        "exec_horizon": served_horizon,
        # The OpenPI RL client then sends [t-1, t] clips and states on the executed-tick clock.
        "memory": {"num_frames": N_OBS, "stride": 1, "proprio": True},
        "history_clock": "ticks",
        "subtasks": list(SUBTASKS),
    }
    logging.info("Serving %s at ws://127.0.0.1:%d", version, args.port)
    WebsocketPolicyServer(policy, host="127.0.0.1", port=args.port, metadata=metadata).serve_forever()


if __name__ == "__main__":
    main()
