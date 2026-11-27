# AntMaze U-Maze pilot handoff

The five seed-0 runs completed 100k environment steps each. Goal success stayed at zero across 710 completed training episodes and 1,050 evaluation episodes. The next test is a single 300k-step run, in the corrected maze described below, to see whether the agent starts reaching the goal.

## Procedure

- Used `AntMaze_UMaze-v4` with fixed start and goal cells from Minari's official evaluation map, whose walls turned out to be mirrored relative to the dataset (see the change below), and a 700-step episode limit. The critic used `r − 1` in its TD target, and evaluation scored the original sparse reward. [U-Maze dataset and evaluation map](https://minari.farama.org/datasets/D4RL/antmaze/umaze-diverse-v2/)
- Used `table3`, 25k random warm-up steps, and 10 deterministic evaluation episodes every 5k steps. Ran five CPU workers in parallel, one per condition. At replay ratio 1, ran `sac`, `no_resets`, and `no_offline_steps`. At ratio 4, ran the two ablations.
- Both SAC+full ablations retained the entire `D4RL/antmaze/umaze-diverse-v2` dataset throughout training with 50/50 online and offline sampling. The scheduled runs reset once at step 64,999 using intervals of 40k online updates at ratio 1 and 160k at ratio 4. Recovery bursts were disabled.

**Change after the pilot:** the `antmaze_umaze` entry now uses the dataset's walls (corridor in column 3, start at (3, 1), goal at (1, 1)) instead of Minari's `eval_env_spec`, whose mirrored walls leave the dataset off the path to the goal, so the pilot's results don't carry over.

## Critic results

Q estimates jumped toward zero after both hard resets. At ratio 4, median critic loss over the final 5k steps was 61 without a reset and 14 with a reset. The all-zero success rates left the behavioral effect of the resets unresolved. The original workstation holds the CSVs in `runs/antmaze_pilot_100k_umaze_rr*` and the summary and figures in `runs/antmaze-pilot-logs/`.

## Proposed 300k follow-up

Start with a fresh seed-0 `no_resets` run at ratio 1 and keep the pilot’s setup, except for the corrected maze. Evaluation now logs the closest distance to the goal and the cells left along the maze to `eval.csv`, and each evaluation's XY trajectories to `trajectories/eval_<step>.npz`, so progress is measurable even when success stays at zero; `saclab.analysis.plot_goal_progress` plots both. If goal success appears consistently across evaluations, extend the reset comparison to 300k and add seeds.

The `antmaze_umaze` entry is now in the [environment registry](../../src/saclab/envs/registry.py) on `exp/antmaze-hipotese-humanoid` (`8f70eed`, corrected maze in `acf723d`), with a test in `tests/test_antmaze.py`. The pilot itself ran from `afda8ef` plus a local patch with the mirrored map (`runs/antmaze-pilot-code` and `runs/antmaze-pilot-logs/umaze-registry.patch` on the original workstation). Install the `robotics` extra with `uv sync --locked --extra robotics --no-dev`, then cache the dataset with `uv run --no-sync saclab collect --env antmaze_umaze`. If the Hugging Face download fails behind a proxy, set `HF_HUB_DISABLE_XET=1` and delete the partial `~/.minari/datasets/D4RL/antmaze/umaze-diverse-v2` folder before retrying.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  uv run --no-sync saclab ablation --env antmaze_umaze --profile table3 \
  --name antmaze_umaze_300k_rr1 --variants no_resets --seeds 0 --workers 1 \
  --set train.device=cpu train.total_steps=300000 train.replay_ratio=1 \
    method.offline_steps=0 method.drop_offline_after_first_reset=false \
    train.checkpoint_every=10000
```
