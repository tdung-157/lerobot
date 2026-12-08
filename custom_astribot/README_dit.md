# Multitask DiT on Astribot serving coffee (`custom_astribot/`, DiT files)

LeRobot `multi_task_dit` trained on `Kronze157/Gen_Astri_serving` with one prompt per subtask, served to the
robot the same way as the FineART-VLA checkpoint: OpenPI WebSocket protocol, OpenPI RL robot client, and the
`eval_web` dashboard.

| Item              | Value                                                                                       |
| ----------------- | ------------------------------------------------------------------------------------------- |
| Model             | `Kronze157/astri_serve_gendata_0812` (private), step 200000 = 100k updates of 320 samples   |
| Input             | `observation.state` (16) + `cam_head`, `cam_left_wrist`, `cam_right_wrist` at t-1 and t      |
| Output            | 24 absolute joint targets (rad) + absolute grippers per request, 30 Hz                      |
| Latency (RTX 5090)| about 150-230 ms per request with the trained 100 DDPM steps                                 |

## Files

- `sbatch_train_dit_gen_astri.sh`, `relabel_tasks_from_subtasks.py`: training (see their headers).
- `serve_dit.py`: the policy server. `--smoke` checks synthetic observations; `--mock` serves a hold policy.
- `stack_dit.sh`: server, robot client and dashboard as systemd user units, like the FineART `stack.sh`.
- `check_serve_dit_replay.py`: replays recorded frames through the server in the client's format.
- `check_prompt_sensitivity.py`: the same prompt check through the raw policy (used on the cluster).

## Prompts

There is no planner: the operator picks the subtask. Use **Subtask** mode in the dashboard (or Task mode,
which is treated the same) with one of these captions, or its index:

0. `left hand: move to the tray and close around the nearest cup`
1. `left hand: put the cup down between the tray and the kettle, then withdraw`
2. `right hand: take hold of the kettle by its handle`
3. `right hand: pour into the cup, then return the kettle upright`
4. `right hand: place the kettle back and move the hand away`
5. `right hand: take the filled cup off the table`

Case, extra spaces and a trailing period are ignored. Any other prompt fails the request, so the attempt is
aborted before the robot moves, and the error lists the valid prompts. The policy was trained to hold the
subtask's last pose once it is done (`hold_after_subtask_end`), so give the next subtask when it stops. A
trained hold is not a safety stop: keep a hand on Stop for the first rollouts.

## Sequence mode: you decide when the next subtask starts

`stack_dit.sh` starts the dashboard with `--subtasks <dataset root>` (default `../data/gen_astri_serv_data`,
set `DATASET`), which lists `meta/subtasks.json` under **Sequence · dataset subtasks**. Each subtask runs as its
own attempt, with its own recording and Pass/Fail, and the sequence keeps them together in Review.

- Pick the first subtask (any of them) and **Start sequence**.
- While it runs: **Pass · start next subtask** scores it and starts the next one right away from the pose it
  ended in. Pass, Fail or Abort alone end it and pause the sequence.
- Paused: the robot holds its pose. The form already points at the next subtask; pick another to retry or
  skip, then **Start subtask** when you are ready. **End sequence** closes it (so does a Task/Subtask attempt).
- A time-out also pauses the sequence. After the last subtask the sequence is complete.

The dashboard change is in `custom_astribot/eval_web` of the checkout `EVAL_ROOT` points to, so it works with
the FineART server as well (start its dashboard with `--subtasks`).

## Observation history

The DiT conditions on frames t-1 and t, one 30 Hz frame apart. The server's metadata asks the OpenPI client
for a 2-frame history (`memory: {num_frames: 2, stride: 1, proprio: true}`) on the executed-tick clock, so the
holds during inference do not count as time, as in the dataset. At an attempt's start the missing frame
repeats the current one, which is how LeRobot pads an episode start. A client without history support can
send single frames; they fill both slots. On held-out frames this changes the arm error by at most 0.002 rad.

## Retiming: slower instead of rejected

The OpenPI robot client rejects a command (and aborts the attempt) when an arm target is more than 0.15 rad from
the measured joints or more than 0.05 rad from the previous target. From the real robot's Home pose the model's
first target is about 0.2 rad away: Home sits at the edge of the simulated start poses, and the model reads the
pose mostly from the images. The training actions themselves also step up to 0.06 rad per tick.

So the server retimes every chunk: the measured pose followed by the 24 targets is one joint-space path, and any
segment where an arm joint moves more than `--max-step-rad` (default 0.03) per 30 Hz tick is split into equal
smaller steps. The robot passes through every target in order, on the same joint path (so the same end-effector
path), just slower there; other segments keep their timing. A slowed chunk returns up to `--max-chunk-ticks`
(default 72, 2.4 s) targets, and the server advertises that as `exec_horizon`. The server log says, per request,
how far the first target was from the measured pose and how much was slowed. `--max-step-rad 0` turns it off.

Checked with the robot client's own `JointCommandGuard` on a real observation from Home: the raw chunks are
rejected at the first tick for all six prompts (0.19-0.21 rad), the retimed ones (24 -> 30 ticks) pass every tick,
also with the arm lagging 4 ticks behind its commands. On held-out simulation frames at most one tick is added.

## Setup (one PC with the GPU, the bridge and the dashboard)

Checkouts side by side under one folder: this branch (`feat/multi-task-dit-subtask-hold`), the checkout with
`custom_astribot/eval_web` and `outputs/astribot-bringup` (default `../lerobot`, set `EVAL_ROOT`), `../openpi`
with its `.venv`, and `../openpi-rl` (OpenPI `feat/rl-post-training`). The model goes in
`../models/astri_serve_gendata_0812` (set `MODEL` otherwise).

```bash
hf download Kronze157/astri_serve_gendata_0812 --local-dir ../models/astri_serve_gendata_0812
uv sync --locked --extra multi_task_dit --extra dataset
HF_HUB_OFFLINE=1 uv run --no-sync python -m custom_astribot.serve_dit \
  --checkpoint ../models/astri_serve_gendata_0812 --smoke      # one synthetic request, prints shape and time
```

The CLIP text and vision weights load from `openai/clip-vit-base-patch16`; run once without
`HF_HUB_OFFLINE=1` if that is not in the Hugging Face cache yet.

## Run

The DiT stack uses the FineART stack's ports (policy 8000, client 8020/8021, dashboard 8080/8081), so stop that
one first (`custom_astribot/eval_web/stack.sh stop` in its checkout).

```bash
custom_astribot/stack_dit.sh server   # load the model; check: journalctl --user -u dit-server -f
custom_astribot/stack_dit.sh mock     # mock robot + dashboard on http://127.0.0.1:8081
custom_astribot/stack_dit.sh robot    # real robot + dashboard on http://127.0.0.1:8080 (bridge up first)
custom_astribot/stack_dit.sh stop     # client first, so the robot holds its position
```

`robot` only connects: nothing moves until Start or Home on the dashboard. Recordings and labels go to
`<EVAL_ROOT>/outputs/astribot-dit-eval`. Bridge bring-up, ROS2 sourcing and the robot YAML are the same as for
FineART (`README.md`, "Bring up the Astribot bridge from this checkout").

Options for `serve_dit.py`: `--exec-horizon` (default 24, the trained `n_action_steps`; lower re-plans more
often), `--num-inference-steps` (fewer DDPM steps are faster but untested on this model).

## Verified

- Held-out episode 390, two frames per subtask, sent as the client sends them: 12/12 frames fit their true
  prompt best; arm error 0.006-0.016 rad with the true prompt (0.038 at one mid-pour frame), 0.014-0.10 rad
  with the others.
  `python -m custom_astribot.check_serve_dit_replay ../models/astri_serve_gendata_0812 <dataset root> 390`
- OpenPI mock robot + dashboard: the client picks up the 2-frame history from the metadata, a Subtask attempt
  ran 5 decisions in 4 s, an unknown prompt aborted with 0 steps, the index shortcut works.
- Not yet run on the real robot or in simulation.
