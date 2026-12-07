"""Make a LeRobot v3.0 dataset's per-frame task the subtask: task_index := subtask_index, in place.

Policies that read only `task` (e.g. multi_task_dit) then train on the subtask text. Updates every place
LeRobot records tasks so they agree:
  data/*.parquet           task_index column := subtask_index
  meta/tasks.parquet       one row per subtask (task_index i -> meta/subtasks.json[i])
  meta/episodes/*.parquet  `tasks` = subtasks the episode contains (in order); stats/task_index/* := stats/subtask_index/*
  meta/stats.json          task_index := subtask_index
  meta/info.json           total_tasks
subtask_index and meta/subtasks.json are kept. Every rewritten file is first copied to --backup.

Usage: python relabel_tasks_from_subtasks.py --root DATASET --backup BACKUP_DIR [--dry-run]
"""

import argparse
import glob
import json
import os
import pathlib
import shutil

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


def write_parquet_atomic(table: pa.Table, path: pathlib.Path) -> None:
    tmp = path.with_suffix(".parquet.tmp")
    pq.write_table(table, tmp)
    os.replace(tmp, path)


def write_json_atomic(obj, path: pathlib.Path) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=4) + "\n")
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=pathlib.Path)
    ap.add_argument("--backup", required=True, type=pathlib.Path)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    root = args.root.resolve()

    info = json.loads((root / "meta/info.json").read_text())
    assert info["codebase_version"].startswith("v3"), info["codebase_version"]
    names = json.loads((root / "meta/subtasks.json").read_text())
    assert isinstance(names, list) and all(isinstance(n, str) for n in names) and len(set(names)) == len(names), names
    data_files = sorted(pathlib.Path(p) for p in glob.glob(str(root / "data/*/*.parquet")))
    ep_files = sorted(pathlib.Path(p) for p in glob.glob(str(root / "meta/episodes/*/*.parquet")))
    assert data_files and ep_files

    # Per-episode ordered list of subtasks, and sanity checks, before touching anything.
    ep_subtasks: dict[int, list[int]] = {}
    for f in data_files:
        t = pq.read_table(f, columns=["episode_index", "frame_index", "subtask_index"])
        for ep in pc.unique(t["episode_index"]).to_pylist():
            sub = t.filter(pc.equal(t["episode_index"], ep)).sort_by("frame_index")["subtask_index"].to_pylist()
            assert all(0 <= s < len(names) for s in sub), (f, ep)
            ep_subtasks[ep] = list(dict.fromkeys(sub))
    n_eps = sum(pq.read_metadata(f).num_rows for f in ep_files)
    assert len(ep_subtasks) == n_eps == info["total_episodes"], (len(ep_subtasks), n_eps, info["total_episodes"])
    print(f"{root}: {len(data_files)} data file(s), {n_eps} episodes, {len(names)} subtasks -> tasks")
    if args.dry_run:
        print("dry run: nothing written")
        return

    # Backup every file this script rewrites (relative layout kept).
    args.backup.mkdir(parents=True, exist_ok=False)
    for f in [*data_files, *ep_files, root / "meta/tasks.parquet", root / "meta/stats.json", root / "meta/info.json"]:
        dst = args.backup / f.relative_to(root)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, dst)
    print(f"backup: {args.backup}")

    # 1. Data: task_index := subtask_index, same type, column order and file metadata.
    for f in data_files:
        t = pq.read_table(f)
        i = t.column_names.index("task_index")
        new = t["subtask_index"].cast(t.schema.field("task_index").type)
        t = t.set_column(i, t.schema.field("task_index"), new).replace_schema_metadata(t.schema.metadata)
        write_parquet_atomic(t, f)

    # 2. Tasks table, in LeRobot's own format (pandas frame indexed by task).
    tasks = pd.DataFrame({"task_index": range(len(names))}, index=pd.Index(names, name="task"))
    tasks.to_parquet(root / "meta/tasks.parquet.tmp")
    os.replace(root / "meta/tasks.parquet.tmp", root / "meta/tasks.parquet")

    # 3. Episodes: task list and task_index stats.
    for f in ep_files:
        t = pq.read_table(f)
        eps = t["episode_index"].to_pylist()
        tasks_col = pa.array([[names[s] for s in ep_subtasks[e]] for e in eps], type=t.schema.field("tasks").type)
        t = t.set_column(t.column_names.index("tasks"), t.schema.field("tasks"), tasks_col)
        for c in t.column_names:
            if c.startswith("stats/task_index/"):
                src = "stats/subtask_index/" + c.split("/")[-1]
                t = t.set_column(t.column_names.index(c), t.schema.field(c), t[src].cast(t.schema.field(c).type))
        write_parquet_atomic(t.replace_schema_metadata(pq.read_schema(f).metadata), f)

    # 4. Dataset stats and info.
    stats = json.loads((root / "meta/stats.json").read_text())
    stats["task_index"] = stats["subtask_index"]
    write_json_atomic(stats, root / "meta/stats.json")
    info["total_tasks"] = len(names)
    write_json_atomic(info, root / "meta/info.json")
    print("done")


if __name__ == "__main__":
    main()
