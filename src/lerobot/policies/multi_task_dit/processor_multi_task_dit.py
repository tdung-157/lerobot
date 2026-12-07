#!/usr/bin/env python

# Copyright 2025 Bryson Jones and The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
from torch import Tensor

from lerobot.configs import PipelineFeatureType, PolicyFeature
from lerobot.lerobot_types import EnvTransition, RobotObservation, TransitionKey
from lerobot.processor import (
    PolicyAction,
    PolicyProcessorPipeline,
    ProcessorStepRegistry,
    TokenizerProcessorStep,
    make_default_policy_processor_steps,
    make_policy_processor_pipelines,
)
from lerobot.processor.pipeline import ProcessorStep
from lerobot.utils.constants import OBS_LANGUAGE, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

from .configuration_multi_task_dit import MultiTaskDiTConfig

# Maps each sample in the batch to its row in the de-duplicated token tensors.
OBS_LANGUAGE_ROW_INDEX = OBS_LANGUAGE + ".row_index"


@dataclass
@ProcessorStepRegistry.register(name="multi_task_dit_task_tokenizer")
class DedupTaskTokenizerProcessorStep(TokenizerProcessorStep):
    """Tokenizes each distinct task string once per batch, and only once ever per string.

    A batch of hundreds of samples carries a handful of distinct task strings, and the frozen
    CLIP text tower is a pure function of the tokens. This step emits tokens for the distinct
    strings only, plus `observation.language.row_index` mapping every sample to its row, so
    the policy runs the tower on U rows instead of B and gathers. Tokenization is cached per
    string, so the Hugging Face tokenizer runs once per task over a whole training run
    rather than on every batch. Done here, on host strings, rather than with `torch.unique`
    on the device, which sorts rows and forces a device sync.

    Subtasks are not tokenized; this policy does not consume them.
    """

    def __post_init__(self):
        super().__post_init__()
        self._token_cache: dict[str, tuple[Tensor, Tensor]] = {}

    def observation(self, observation: RobotObservation) -> RobotObservation:
        task = self.get_task(self.transition)
        if task is None:
            raise ValueError("Task cannot be None")

        unique = list(dict.fromkeys(task))
        missing = [t for t in unique if t not in self._token_cache]
        if missing:
            tokenized = self._tokenize_text(missing)
            for i, text in enumerate(missing):
                self._token_cache[text] = (
                    tokenized["input_ids"][i],
                    tokenized["attention_mask"][i].to(dtype=torch.bool),
                )
        row_of = {text: i for i, text in enumerate(unique)}
        tokens = torch.stack([self._token_cache[t][0] for t in unique])
        mask = torch.stack([self._token_cache[t][1] for t in unique])
        row_index = torch.tensor([row_of[t] for t in task], dtype=torch.long)

        target_device = self._detect_device(self.transition)
        if target_device is not None:
            tokens, mask, row_index = (
                tokens.to(target_device),
                mask.to(target_device),
                row_index.to(target_device),
            )

        new_observation = dict(observation)
        new_observation[OBS_LANGUAGE_TOKENS] = tokens
        new_observation[OBS_LANGUAGE_ATTENTION_MASK] = mask
        new_observation[OBS_LANGUAGE_ROW_INDEX] = row_index
        return new_observation


def next_task_start_table(dataset_root: str | Path) -> np.ndarray:
    """For every global frame ``index``: the global index of the first frame of the NEXT task in the same episode.

    ``-1`` where the frame's task runs to the end of its episode (episode ends are already padded by the
    dataset repeating the last frame) and for indices the dataset does not have. Read from the
    ``index`` / ``episode_index`` / ``task_index`` columns of ``data/*/*.parquet``.
    """
    files = sorted(Path(dataset_root).glob("data/*/*.parquet"))
    if not files:
        raise FileNotFoundError(f"No data/*/*.parquet under {dataset_root}")
    cols = ["index", "episode_index", "frame_index", "task_index"]
    parts = [pq.read_table(f, columns=cols) for f in files]
    index = np.concatenate([t["index"].to_numpy() for t in parts]).astype(np.int64)
    episode = np.concatenate([t["episode_index"].to_numpy() for t in parts]).astype(np.int64)
    frame = np.concatenate([t["frame_index"].to_numpy() for t in parts]).astype(np.int64)
    task = np.concatenate([t["task_index"].to_numpy() for t in parts]).astype(np.int64)
    order = np.lexsort((frame, episode))
    index, episode, task = index[order], episode[order], task[order]

    table = np.full(int(index.max()) + 1, -1, dtype=np.int64)
    n = len(index)
    # A new run starts where the episode or the task changes; each run's next start is the following run's
    # first frame when that run belongs to the same episode.
    run_start = np.flatnonzero(np.r_[True, (episode[1:] != episode[:-1]) | (task[1:] != task[:-1])])
    run_end = np.r_[run_start[1:], n]
    for a, b in zip(run_start, run_end, strict=True):
        if b < n and episode[b] == episode[a]:
            table[index[a:b]] = index[b]
    return table


@dataclass
@ProcessorStepRegistry.register(name="multi_task_dit_subtask_boundary_hold")
class SubtaskBoundaryHoldStep(ProcessorStep):
    """Training only: hold the active task's last action for the chunk steps that fall in the next task.

    A sample is conditioned on the task (here: subtask) of its current frame ``t``, but its action chunk
    can run into the next subtask. Those steps are replaced with the current subtask's last action, so a
    policy commanded with one subtask learns to stop when it is done instead of flowing into the next.
    Runs on absolute, unnormalized actions (before the normalizer).

    The DiT action window starts ``n_obs_steps - 1`` frames before ``t`` (``action_delta_indices``), so
    chunk step ``k`` is frame ``t - (n_obs_steps - 1) + k``. Boundaries come from a per-frame table built
    from the dataset's ``task_index`` column; :meth:`bind_dataset` loads it once the trainer has the
    dataset. Unbound, disabled, or without an action chunk (inference), the step does nothing.
    """

    enabled: bool = False
    n_obs_steps: int = 1
    _next_start: np.ndarray | None = field(default=None, init=False, repr=False)

    def bind_dataset(self, dataset_root: str | Path) -> None:
        self._next_start = next_task_start_table(dataset_root)
        held = int((self._next_start >= 0).sum())
        logging.info(f"Subtask boundary hold bound to {dataset_root}: {held} frames have a next subtask")

    def get_config(self) -> dict[str, Any]:
        return {"enabled": self.enabled, "n_obs_steps": self.n_obs_steps}

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        if not self.enabled:
            return transition
        action = transition.get(TransitionKey.ACTION)
        if not isinstance(action, torch.Tensor) or action.ndim != 3:
            return transition
        if self._next_start is None:
            raise RuntimeError(
                "hold_after_subtask_end is on but the step was never bound to a dataset; "
                "the trainer must call bind_dataset() before training."
            )
        complementary = transition.get(TransitionKey.COMPLEMENTARY_DATA) or {}
        index = complementary.get("index")
        if index is None:
            raise ValueError("SubtaskBoundaryHoldStep needs each sample's global frame `index`.")
        index = torch.as_tensor(index).reshape(-1).cpu().numpy().astype(np.int64)
        if len(index) != action.shape[0]:
            raise ValueError(f"batch size mismatch: action {action.shape[0]}, index {len(index)}")

        horizon = action.shape[1]
        window_start = index - (self.n_obs_steps - 1)
        in_range = (index >= 0) & (index < len(self._next_start))
        next_start = np.where(in_range, self._next_start[np.clip(index, 0, len(self._next_start) - 1)], -1)
        # Chunk steps 0..keep-1 are frames of the current subtask (or earlier); step `keep` is the next one's first.
        keep = next_start - window_start
        rows = np.flatnonzero((next_start >= 0) & (keep < horizon))
        if len(rows) == 0:
            return transition
        new_action = action.clone()
        for b in rows:
            new_action[b, keep[b] :] = new_action[b, keep[b] - 1]
        new_transition = transition.copy()
        new_transition[TransitionKey.ACTION] = new_action
        return new_transition

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        return features


def make_multi_task_dit_pre_post_processors(
    config: MultiTaskDiTConfig,
    dataset_stats: dict[str, dict[str, torch.Tensor]] | None = None,
) -> tuple[
    PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    PolicyProcessorPipeline[PolicyAction, PolicyAction],
]:
    """
    Constructs pre-processor and post-processor pipelines for a Multi-Task DiT policy.

    The pre-processing pipeline prepares the input data for the model by:
    1. Renaming features.
    2. Adding a batch dimension.
    3. Tokenizing the distinct language task descriptions (if present), with a per-sample row index.
    4. Moving the data to the specified device.
    5. Normalizing the input and output features based on dataset statistics.

    The post-processing pipeline handles the model's output by:
    1. Unnormalizing the output features to their original scale.
    2. Moving the data to the CPU.

    Args:
        config: The configuration object for the Multi-Task DiT policy,
            containing feature definitions, normalization mappings, and device information.
        dataset_stats: A dictionary of statistics used for normalization.
            Defaults to None.

    Returns:
        A tuple containing the configured pre-processor and post-processor pipelines.
    """

    steps = make_default_policy_processor_steps(config, dataset_stats, normalizer_device=config.device)

    input_steps = [
        steps.rename_observations,
        steps.add_batch_dim,
        # Must see absolute, unnormalized actions, so it runs before the normalizer.
        SubtaskBoundaryHoldStep(enabled=config.hold_after_subtask_end, n_obs_steps=config.n_obs_steps),
        DedupTaskTokenizerProcessorStep(
            tokenizer_name=config.text_encoder_name,
            padding=config.tokenizer_padding,
            padding_side=config.tokenizer_padding_side,
            max_length=config.tokenizer_max_length,
            truncation=config.tokenizer_truncation,
        ),
        steps.to_device,
        steps.normalize,
    ]
    output_steps = [
        steps.unnormalize,
        steps.to_cpu,
    ]

    return make_policy_processor_pipelines(input_steps=input_steps, output_steps=output_steps)
