# Reset and replay ratio experiment handoff

## Research question

Does a hard reset hurt SAC+full more at a higher replay ratio, and does that pattern recur across control tasks? The new study tests this on benchmarks outside the original Appendix G. Measure training stability through evaluation return, goal success, and recovery after a reset. [Paper, §3.3 and Appendix G](../paper/sestini2026_text.txt) · [Study slides](../presentation.typ)

In the 300k-step Humanoid-v5 reproduction at replay ratio 1, both variants with resets lost return after the resets at 125k and 225k. Across four seeds per ablation, the final scores (mean ± SD, evaluations from 270k to 300k) were 2,517 ± 1,417 without resets and 1,733 ± 199 without the post-reset replay burst. The reset-free variant also kept external offline data throughout training. The follow-up varies the replay ratio and matches offline-data exposure to isolate the reset effect. [Humanoid results](../resultados-humanoid.md)

## Benchmarks

| Task | Coordination demand | Protocol |
| --- | --- | --- |
| MuJoCo HumanoidStandup | Coordinate the body to stand from the ground and remain upright | Record the exact environment version, wrappers, and offline dataset from the run configuration. |
| Robotics Pick-and-Place | Grasp an object and move it to a target | Record the environment version, reward mode, and offline dataset. Track success using the environment’s goal indicator. |
| Robotics AntMaze | Navigate a quadruped from a fixed start to a fixed goal | Use the fixed medium-maze map and `D4RL/antmaze/medium-diverse-v2`. Apply `r - 1` in the TD target and evaluate with the original reward. [AntMaze implementation](https://github.com/luizth/inf-rl-sac/commit/afda8ef) · [Reward shift](https://github.com/luizth/inf-rl-sac/commit/64b8742) |

Record the observation and action dimensions seen by the policy, the episode limit, and steps to goal where applicable. Use these as task descriptors when reporting where the interaction appears.

## Proposed run matrix

Use the `table3` profile, 300k environment steps, 25k random warm-up steps, and seeds `0–4` per condition. Evaluate every 5k steps over 10 deterministic episodes using the same evaluation setup within each task. These are proposed settings for the matched runs.

| Condition | Online updates per environment step | Reset interval in online updates | saclab variant |
| --- | ---: | ---: | --- |
| Plain SAC baseline | 1 | Off | `sac` |
| SAC+full, reset-free | 1 | Off | `no_resets` |
| SAC+full, reset-free | 4 | Off | `no_resets` |
| SAC+full, scheduled reset | 1 | 100,000 | `no_offline_steps` |
| SAC+full, scheduled reset | 4 | 400,000 | `no_offline_steps` |

- **Match reset timing.** Multiply the target interval in environment steps by the online replay ratio. Both schedules target resets near 125k and 225k environment steps. Verify the actual step counts in `events.csv`. Set `train.replay_ratio` and `method.reset_interval` accordingly. [Trainer](../../src/saclab/training/trainer.py) · [Reset hook](../../src/saclab/method/resets.py)
- **Isolate the network reset.** Use zero recovery updates in the four SAC+full cells and set `method.drop_offline_after_first_reset=false`. Keep LayerNorm, the offline dataset, and the sampling mixture fixed within each task. Keeping the dataset throughout is a deliberate change from the paper’s schedule. [Variants](../../src/saclab/method/components.py) · [Offline data hook](../../src/saclab/method/offline_data.py)
- **Audit runs already in progress.** Reuse a completed run in the matrix when its configuration and event log match. The existing AntMaze seed-0 pilots use a 100k budget and replay ratio 1. Their scheduled reset falls outside that budget, and the fixed map landed after those pilots. [Pilot record](https://github.com/luizth/inf-rl-sac/commit/2d11b93)

## AntMaze U-Maze and Medium 100k CPU pilot

Run seed `0` in all five conditions for 100k environment steps per maze. Run U-Maze first, then Medium, with five CPU workers per maze. Use the fixed start and goal from each dataset’s evaluation map. Keep the `table3` profile, 25k random warm-up steps, 10 deterministic evaluation episodes every 5k steps, and `r - 1` in the TD target. Use the full offline dataset throughout the four SAC+full conditions and set recovery updates to zero. [U-Maze dataset](https://minari.farama.org/datasets/D4RL/antmaze/umaze-diverse-v2/) · [Medium dataset](https://minari.farama.org/datasets/D4RL/antmaze/medium-diverse-v2/)

For this pilot, shorten the reset interval to 40k environment steps after warm-up. Set `method.reset_interval` to 40,000 online updates at replay ratio 1 and 160,000 at ratio 4. Both scheduled conditions should reset once near 65k, leaving about 35k steps to observe recovery.

Use the AntMaze revision `afda8ef` with an `antmaze_umaze` registry entry for `AntMaze_UMaze-v4` and `D4RL/antmaze/umaze-diverse-v2`. Install the `robotics` extra with `uv` and cache both datasets before starting the workers. The two replay-ratio groups run concurrently with three and two workers, one CPU process per condition. Outputs go to the local, Git-ignored `runs/antmaze_pilot_100k_*` directories.

```bash
(
  set -e
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  uv sync --locked --extra robotics --no-dev
  uv run --no-sync saclab collect --env antmaze_umaze
  uv run --no-sync saclab collect --env antmaze_medium

  run_pilot() {
    local env="$1" ratio="$2" interval="$3" workers="$4"
    shift 4
    uv run --no-sync saclab ablation --env "$env" --profile table3 \
      --name "antmaze_pilot_100k_${env#antmaze_}_rr${ratio}" --variants "$@" \
      --seeds 0 --workers "$workers" \
      --set train.device=cpu train.total_steps=100000 "train.replay_ratio=$ratio" \
        "method.reset_interval=$interval" method.offline_steps=0 \
        method.drop_offline_after_first_reset=false train.checkpoint_every=10000
  }

  for env in antmaze_umaze antmaze_medium; do
    run_pilot "$env" 1 40000 3 sac no_resets no_offline_steps &
    rr1=$!
    run_pilot "$env" 4 160000 2 no_resets no_offline_steps &
    rr4=$!
    failed=0
    wait "$rr1" || failed=1
    wait "$rr4" || failed=1
    if (( failed )); then exit 1; fi
  done
)
```

Check for five `done` markers per maze, one reset in each scheduled run, and zero burst updates. Within each maze, compare return and goal-success traces before and after the reset against the reset-free run at the same ratio. Record environment steps to recovery and wall-clock runtime before deciding whether to launch the full matrix.

## Paper replay burst comparison

The paper uses 6,400 replay-only updates at a reset and a sustained online replay ratio of 1. To test that burst separately, reuse the two ratio-1 cells and add two matched conditions with 6,400 replay-buffer updates at each scheduled milestone, one with a reset and one without. Use the agent’s replay buffer for both bursts and keep the online sampling mixture fixed. The current hook ties the burst to the reset and uses the active sampler. An independent burst trigger and buffer-only sampling are needed for this comparison. With the existing hooks, a matched `full` versus `no_offline_steps` comparison estimates the burst’s effect conditional on a reset. [Paper, §3.3](../paper/sestini2026_text.txt) · [Training context](../../src/saclab/training/context.py)

## Analysis and deliverables

1. **Estimate the interaction within each task.** Average each seed’s evaluation scores over the final 10% of the budget. For each matched seed at each replay ratio, subtract the reset-free score from the scheduled-reset score. The difference between those two reset effects, ratio 4 minus ratio 1, estimates the interaction. The hypothesis predicts a negative reset effect at ratio 4 and a negative interaction.
2. **Show learning and recovery.** Report per-seed values and mean ± SD. Plot evaluation traces against environment steps with reset markers. For each reset, report the last score before it, the first score after it, and environment steps to regain the prior score. Mark recovery as censored when the run ends first. Report online and burst updates separately.
3. **Hand off the evidence.** Keep the code revision, environment and dataset IDs, resolved `config.json`, `eval.csv`, `events.csv`, and `done` per run. Produce a within-task comparison table, learning curves, and a reset recovery table for the slides. For Pick-and-Place, capture the goal indicator explicitly since the current evaluator computes success from a return threshold. [Evaluator](../../src/saclab/training/evaluator.py)
