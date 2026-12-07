"""SubtaskBoundaryHoldStep: chunk steps that fall in the next subtask repeat the current subtask's last action."""

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from lerobot.lerobot_types import TransitionKey
from lerobot.policies.multi_task_dit.processor_multi_task_dit import (
    SubtaskBoundaryHoldStep,
    next_task_start_table,
)
from lerobot.processor import create_transition

# Episode 0: 10 frames, subtasks 0 | 1 | 2 starting at frames 0, 3, 7. Episode 1: 5 frames of subtask 3.
EP0_TASKS = [0, 0, 0, 1, 1, 1, 1, 2, 2, 2]
EP1_TASKS = [3, 3, 3, 3, 3]
HORIZON = 6
N_OBS = 2  # DiT default: the action window starts one frame before the current frame.


@pytest.fixture
def root(tmp_path):
    tasks = EP0_TASKS + EP1_TASKS
    table = pa.table(
        {
            "index": np.arange(len(tasks), dtype=np.int64),
            "episode_index": np.array([0] * len(EP0_TASKS) + [1] * len(EP1_TASKS), dtype=np.int64),
            "frame_index": np.array(list(range(len(EP0_TASKS))) + list(range(len(EP1_TASKS))), dtype=np.int64),
            "task_index": np.array(tasks, dtype=np.int64),
        }
    )
    path = tmp_path / "data" / "chunk-000"
    path.mkdir(parents=True)
    # Rows shuffled on disk: the table must not depend on file order.
    pq.write_table(table.take(np.random.default_rng(0).permutation(len(tasks))), path / "file-000.parquet")
    return tmp_path


def _chunks(global_index: list[int], episode_len: dict[int, int]) -> torch.Tensor:
    """Action chunks whose every value is the (clamped) frame number of that chunk step, like the dataset pads."""
    rows = []
    for g in global_index:
        ep, f = (0, g) if g < len(EP0_TASKS) else (1, g - len(EP0_TASKS))
        frames = [min(max(f - (N_OBS - 1) + k, 0), episode_len[ep] - 1) for k in range(HORIZON)]
        rows.append(torch.tensor(frames, dtype=torch.float32)[:, None].repeat(1, 3))
    return torch.stack(rows)


def _run(step, global_index):
    lens = {0: len(EP0_TASKS), 1: len(EP1_TASKS)}
    action = _chunks(global_index, lens)
    out = step(create_transition(action=action, complementary_data={"index": torch.tensor(global_index)}))
    return out[TransitionKey.ACTION][:, :, 0].tolist(), action[:, :, 0].tolist()


def test_table(root):
    table = next_task_start_table(root)
    # Frames of subtask 0 point at frame 3, subtask 1 at frame 7; the last subtask of each episode has none.
    assert table.tolist() == [3, 3, 3, 7, 7, 7, 7, -1, -1, -1, -1, -1, -1, -1, -1]


def test_hold_replaces_next_subtask_steps(root):
    step = SubtaskBoundaryHoldStep(enabled=True, n_obs_steps=N_OBS)
    step.bind_dataset(root)
    held, raw = _run(step, [0, 1, 3, 5, 8, 12])
    # t=0: window frames 0,0,1,2,3,4 (frame -1 is padded to 0); frames 3,4 belong to subtask 1 -> hold frame 2.
    assert raw[0] == [0, 0, 1, 2, 3, 4] and held[0] == [0, 0, 1, 2, 2, 2]
    # t=1: window frames 0..5; next subtask starts at frame 3 (chunk step 3).
    assert held[1] == [0, 1, 2, 2, 2, 2]
    # t=3 (first frame of subtask 1): window frames 2..7; step 0 is the previous subtask's frame and is kept,
    # frame 7 starts subtask 2 -> held at frame 6.
    assert raw[2] == [2, 3, 4, 5, 6, 7] and held[2] == [2, 3, 4, 5, 6, 6]
    # t=5: frames 4..9, subtask 2 starts at frame 7 (step 3).
    assert held[3] == [4, 5, 6, 6, 6, 6]
    # t=8: last subtask of episode 0 -> untouched (episode-end padding already repeats the last frame).
    assert held[4] == raw[4]
    # Episode 1 has a single subtask -> untouched.
    assert held[5] == raw[5]


def test_noop_when_disabled_or_without_chunk(root):
    off = SubtaskBoundaryHoldStep(enabled=False, n_obs_steps=N_OBS)
    held, raw = _run(off, [1])
    assert held == raw
    on = SubtaskBoundaryHoldStep(enabled=True, n_obs_steps=N_OBS)
    # Inference: no action in the transition -> nothing to do, no dataset needed.
    obs_only = create_transition(observation={"observation.state": torch.zeros(1, 4)})
    assert on(obs_only) is obs_only


def test_unbound_step_refuses_to_train():
    step = SubtaskBoundaryHoldStep(enabled=True, n_obs_steps=N_OBS)
    with pytest.raises(RuntimeError, match="bind_dataset"):
        step(create_transition(action=torch.zeros(1, HORIZON, 3), complementary_data={"index": torch.tensor([0])}))


def test_config_roundtrip_has_no_dataset():
    step = SubtaskBoundaryHoldStep(enabled=True, n_obs_steps=N_OBS)
    assert step.get_config() == {"enabled": True, "n_obs_steps": N_OBS}
