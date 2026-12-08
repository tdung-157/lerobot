"""Replay recorded frames through serve_dit exactly as the OpenPI client sends them, and score the chunks.

For two frames per subtask of one episode, send uint8 RGB clips of frames [t-1, t] with each of the six
prompts, and compare the returned targets with the recorded actions (arm: mean |error| in rad over the
chunk). The true prompt should give the lowest error. Also reports a single-frame request (no history),
and how the server's retiming would change the chunk (scored without it, so timing matches the recording).

Usage: python -m custom_astribot.check_serve_dit_replay <model dir> <dataset root> <episode index>
"""

import sys
from pathlib import Path

import numpy as np
import torch

from custom_astribot.serve_dit import (
    CAMERAS,
    STATE,
    SUBTASKS,
    AstribotPolicy,
    DiTRunner,
    checkpoint_dir,
    retime,
)
from lerobot.datasets.lerobot_dataset import LeRobotDataset


def to_uint8(image: torch.Tensor) -> np.ndarray:
    """Dataset CHW float in [0, 1] -> the HWC uint8 RGB a robot camera sends."""
    return (image.permute(1, 2, 0).numpy() * 255).round().clip(0, 255).astype(np.uint8)


def main() -> None:
    """Score the served chunks on one episode."""
    model, root, episode = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
    policy = AstribotPolicy(DiTRunner(checkpoint_dir(model), "cuda", None), "replay", 24, max_step=None)
    ds = LeRobotDataset("local/replay", root=root, episodes=[episode])
    subtask = np.array([int(ds.hf_dataset[i]["subtask_index"]) for i in range(len(ds))])
    recorded = torch.stack([ds.hf_dataset[i]["action"] for i in range(len(ds))]).numpy()
    print(f"episode {episode}: {len(ds)} frames")
    wrong = 0
    for s in range(len(SUBTASKS)):
        frames = np.flatnonzero(subtask == s)
        for f in (int(frames[len(frames) // 3]), int(frames[2 * len(frames) // 3])):
            prev, cur = ds[f - 1], ds[f]
            obs = {
                src: np.stack([to_uint8(prev[name]), to_uint8(cur[name])]) for src, name in CAMERAS.items()
            }
            obs[STATE] = np.stack([prev["observation.state"].numpy(), cur["observation.state"].numpy()])
            truth = recorded[f : f + 24]

            def arm_error(request: dict, truth: np.ndarray = truth) -> float:
                torch.manual_seed(0)
                actions = policy.infer(request)["actions"][: len(truth)]
                return float(np.abs(actions[:, :14] - truth[:, :14]).mean())

            errors = [arm_error({**obs, "prompt": f"/subtask {p}"}) for p in SUBTASKS]
            torch.manual_seed(0)
            chunk = policy.infer({**obs, "prompt": str(s)})["actions"]
            timed, slowed = retime(obs[STATE][-1], chunk, 0.03, 72)
            single = {src: clip[-1] for src, clip in obs.items()}
            others = [e for i, e in enumerate(errors) if i != s]
            best = int(np.argmin(errors))
            wrong += best != s
            print(
                f"frame {f:4d} subtask {s}: true prompt {errors[s]:.4f} rad, other prompts "
                f"{min(others):.4f}-{max(others):.4f}, single frame {arm_error({**single, 'prompt': str(s)}):.4f}, "
                f"retiming: {'none' if not slowed else f'{slowed} segment(s), 24 -> {len(timed)} ticks'}"
                + ("" if best == s else f"  <- prompt {best} fits better")
            )
    print(f"{2 * len(SUBTASKS) - wrong}/{2 * len(SUBTASKS)} frames fit their true prompt best")


if __name__ == "__main__":
    main()
