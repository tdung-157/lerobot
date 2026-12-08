"""Does the trained DiT use its language input? Same frame, same seed, all 6 subtask prompts.

Usage: python custom_astribot/check_prompt_sensitivity.py <pretrained_model dir> <dataset root> <episode index>

For a few held-out frames, predict the first action chunk (n_action_steps) under every subtask prompt with
identical randomness, and compare each to the recorded actions (absolute joints, rad; grippers 0-100).
"""

import json
import sys

import numpy as np
import pyarrow.parquet as pq
import torch

import lerobot.policies.multi_task_dit.processor_multi_task_dit  # noqa: F401  (registers the DiT steps)
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.multi_task_dit.modeling_multi_task_dit import MultiTaskDiTPolicy
from lerobot.processor import PolicyProcessorPipeline
from lerobot.processor.converters import policy_action_to_transition, transition_to_policy_action

ckpt, root, episode = sys.argv[1], sys.argv[2], int(sys.argv[3])
with open(f"{root}/meta/subtasks.json") as fh:
    names = json.load(fh)
policy = MultiTaskDiTPolicy.from_pretrained(ckpt).to("cuda").eval()
pre = PolicyProcessorPipeline.from_pretrained(ckpt, config_filename="policy_preprocessor.json")
post = PolicyProcessorPipeline.from_pretrained(
    ckpt,
    config_filename="policy_postprocessor.json",
    to_transition=policy_action_to_transition,
    to_output=transition_to_policy_action,
)
ds = LeRobotDataset("local/gen_astri", root=root, episodes=[episode])
t = pq.read_table(
    f"{root}/data/chunk-000/file-000.parquet",
    columns=["episode_index", "frame_index", "subtask_index", "action"],
).to_pandas()
t = t[t.episode_index == episode].sort_values("frame_index")
sub = t.subtask_index.to_numpy()
acts = np.stack(t.action.to_numpy()).astype(np.float64)
K = policy.config.n_action_steps

print(f"checkpoint {ckpt}\nheld-out episode {episode}: {len(t)} frames, n_action_steps {K}")
for s in (0, 2, 3, 5):
    frames = np.flatnonzero(sub == s)
    f = int(frames[len(frames) // 3])  # early-middle of the subtask, chunk stays inside it
    item = ds[f]
    gt = acts[f : f + K]
    rows = []
    for p, prompt in enumerate(names):
        obs = {k: v for k, v in item.items() if k.startswith("observation.")}
        obs["task"] = prompt
        policy.reset()
        torch.manual_seed(0)
        batch = pre(obs)
        first = policy.select_action(batch)
        chunk = torch.cat([first[None], torch.stack(list(policy._queues["action"]))], 0)  # (K, B, D)
        chunk = post(chunk.transpose(0, 1))[0].float().cpu().numpy()  # (K, D) unnormalized
        n = min(len(gt), len(chunk))
        arm_err = np.abs(chunk[:n, :14] - gt[:n, :14]).mean()
        grip_err = np.abs(chunk[:n, 14:] - gt[:n, 14:]).mean()
        rows.append((p, arm_err, grip_err, chunk))
    base = rows[s][3]
    print(f"\nframe {f} (true subtask {s}: {names[s]})")
    print(
        "  prompt                                                                      | arm err rad | grip err | arm diff vs true-prompt chunk"
    )
    for p, ae, ge, ch in rows:
        mark = "<- true" if p == s else ""
        print(
            f"  {p} {names[p][:72]:72s} | {ae:11.4f} | {ge:8.2f} | {np.abs(ch[:, :14] - base[:, :14]).mean():.4f} {mark}"
        )
