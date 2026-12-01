"""Derive a FineART-VLA training copy of the Motion2 coffee-making dataset.

The source (``m2v6_coffee_making_3_clean_labeled``, built from the FLORA run) already carries the
layout FineART reads: ``language_persistent`` with one ``style=subtask`` row per human step label,
an empty ``language_events`` column, flat joint names and one task. This script leaves the source
byte-identical and writes ``--dst`` with its own ``meta/`` and ``data/`` (a few MB) and a symlink
to the source's ``videos/``:

1. ``task`` is set to ``--task`` (default ``Make a coffee``). The source task is the ~114-token
   FLORA rewarder instruction; with ``tokenizer_max_length=128`` the high-level sample
   ``User: <task> Assistant: <subtask>`` would be truncated into its own target.
2. ``meta/stats.json``: the ``action`` entry is replaced by stats in relative space (actions minus
   the chunk-start state for the 14 arm joints, grippers absolute) over every valid
   ``--chunk_size`` chunk. All other entries are kept. Training reads normalization stats from
   this file, so absolute-action stats would normalize the deltas wrongly.
3. ``meta/fineart_conversion.json`` marks the copy; ``sbatch_train_coffee.sh`` refuses anything
   without it, and checks its ``chunk_size`` against the training config.

Checks: relative-action mask is exactly 14 arm dims + 2 absolute grippers; every episode has
subtask rows; frames are contiguous; the kept state q01/q99 match the data.

Usage (once, CPU only, about a minute):
    uv run --no-sync python custom_motion2/make_fineart_coffee_dataset.py \
        --src /mnt/data/dungnt232_1/data/m2v6_coffee_making_3_clean_labeled \
        --dst /mnt/data/dungnt232_1/data/m2v6_coffee_making_3_clean_labeled_fineart
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from lerobot.datasets.compute_stats import compute_relative_action_stats
from lerobot.datasets.io_utils import write_tasks
from lerobot.processor import RelativeActionsProcessorStep
from lerobot.utils.constants import LANGUAGE_PERSISTENT

EXCLUDE_JOINTS = ["gripper"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--dst", type=Path, required=True)
    parser.add_argument("--task", default="Make a coffee", help="the one task string (use it at deploy time too)")
    parser.add_argument("--chunk_size", type=int, default=16, help="must match policy.chunk_size")
    parser.add_argument("--num_workers", type=int, default=1, help=">1 makes quantiles depend on thread order")
    args = parser.parse_args()
    src, dst = args.src.resolve(), args.dst.absolute()

    info = json.loads((src / "meta" / "info.json").read_text())
    if LANGUAGE_PERSISTENT not in info["features"]:
        raise SystemExit(f"{src} has no {LANGUAGE_PERSISTENT}; build it with flora's export_labeled_dataset.py")
    if dst.exists() or dst.is_symlink():
        raise SystemExit(f"{dst} already exists; remove it first to rebuild")

    names = info["features"]["action"]["names"]
    if info["features"]["observation.state"]["names"] != names:
        raise SystemExit("observation.state and action names differ")
    mask = RelativeActionsProcessorStep(enabled=True, exclude_joints=EXCLUDE_JOINTS, action_names=names)
    mask = mask._build_mask(len(names))
    if mask != [True] * 14 + [False] * 2:
        raise SystemExit(f"unexpected relative-action mask {mask} for names {names}")

    dst.mkdir(parents=True)
    shutil.copytree(src / "meta", dst / "meta")
    shutil.copytree(src / "data", dst / "data")
    (dst / "videos").symlink_to(src / "videos", target_is_directory=True)

    # --- task -------------------------------------------------------------------------------
    old_task = pq.read_table(src / "meta" / "tasks.parquet").to_pandas().index.tolist()
    if len(old_task) != 1:
        raise SystemExit(f"expected one task in the source, found {len(old_task)}")
    write_tasks(pd.DataFrame({"task_index": [0]}, index=pd.Index([args.task], name="task")), dst)
    for path in sorted((dst / "meta" / "episodes").glob("chunk-*/file-*.parquet")):
        t = pq.read_table(path)
        i = t.column_names.index("tasks")
        t = t.set_column(i, "tasks", pa.array([[args.task]] * t.num_rows, type=t.schema.field(i).type))
        pq.write_table(t, path)

    # --- checks + arrays for stats -------------------------------------------------------------
    all_ep, all_state, all_action = [], [], []
    n_subtasks = 0
    for path in sorted((dst / "data").glob("chunk-*/file-*.parquet")):
        table = pq.read_table(path)
        ep = np.asarray(table.column("episode_index").to_numpy())
        ts = np.asarray(table.column("timestamp").to_numpy())
        frame = np.asarray(table.column("frame_index").to_numpy())
        if set(table.column("task_index").to_pylist()) != {0}:
            raise SystemExit(f"{path}: task_index is not all 0")
        for e in np.unique(ep):
            sel = ep == e
            if not (np.all(np.diff(frame[sel]) == 1) and np.all(np.diff(ts[sel]) > 0)):
                raise SystemExit(f"{path}: episode {e} frames are not contiguous and time-ordered")
            rows = table.column(LANGUAGE_PERSISTENT)[int(np.argmax(sel))].as_py()
            subs = [r for r in rows if r["style"] == "subtask"]
            if not subs or min(r["timestamp"] for r in subs) > ts[sel].min() + 1e-3:
                raise SystemExit(f"episode {e}: no subtask active at its first frame")
            n_subtasks += len(subs)
        all_ep.append(ep)
        all_state.append(np.stack(table.column("observation.state").to_numpy(zero_copy_only=False)))
        all_action.append(np.stack(table.column("action").to_numpy(zero_copy_only=False)))

    episodes = np.concatenate(all_ep)
    state = np.concatenate(all_state).astype(np.float32)
    action = np.concatenate(all_action).astype(np.float32)
    if len(episodes) != info["total_frames"]:
        raise SystemExit(f"read {len(episodes)} rows but info.json says {info['total_frames']} frames")

    # --- stats.json: relative-space action stats, everything else kept -------------------------
    stats_path = dst / "meta" / "stats.json"
    stats = json.loads(stats_path.read_text())
    rel = compute_relative_action_stats(
        hf_dataset={"action": action, "observation.state": state, "episode_index": episodes},
        features=info["features"],
        chunk_size=args.chunk_size,
        exclude_joints=EXCLUDE_JOINTS,
        num_workers=args.num_workers,
    )
    stats["action"] = {k: np.asarray(v).tolist() for k, v in rel.items()}
    for q, p in (("q01", 1), ("q99", 99)):
        err = np.abs(np.percentile(state, p, axis=0) - np.asarray(stats["observation.state"][q])).max()
        if err > 1e-2:
            raise SystemExit(f"source observation.state {q} is off by {err:.3f} from the data; fix stats first")
    stats_path.write_text(json.dumps(stats, indent=4) + "\n")

    (dst / "meta" / "fineart_conversion.json").write_text(
        json.dumps(
            {
                "source": str(src),
                "task": args.task,
                "source_task": old_task[0],
                "subtask_source": "human step labels (meta/lerobot_annotations.json via flora export)",
                "subtask_rows": n_subtasks,
                "relative_action_stats": {"chunk_size": args.chunk_size, "exclude_joints": EXCLUDE_JOINTS},
            },
            indent=2,
        )
        + "\n"
    )
    a = stats["action"]
    print(f"wrote {dst}: {len(episodes)} frames, {len(np.unique(episodes))} episodes, {n_subtasks} subtask rows")
    print("relative action q01:", np.round(a["q01"], 3).tolist())
    print("relative action q99:", np.round(a["q99"], 3).tolist())


if __name__ == "__main__":
    main()
