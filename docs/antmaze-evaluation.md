# AntMaze evaluation and training rewards

U-Maze and Medium record how close the ant gets to the goal and which route it takes, even when goal success stays at zero. The evaluation metrics use the same geometry for both training rewards.

## XY and maze distance

`EnvSpec.goal_in_obs` enables tracking. In the flattened AntMaze observation, `obs[0:2]` is `achieved_goal`, the torso’s XY position, and `obs[2:4]` is `desired_goal`, the goal’s XY position. Evaluation records the reset position and the position after every action. Each trace stores the episode’s goal separately. [Observation layout and geometry](../src/saclab/envs/maze.py) · [Evaluator](../src/saclab/training/evaluator.py)

- **XY distance** is the Euclidean norm `sqrt((x − goal_x)² + (y − goal_y)²)` in simulator units. The closest distance is the minimum over the trace, including the reset point. The final distance uses the last point.
- **Maze distance** counts the fewest four-neighbor moves through free cells to the goal cell. Cells are 4 simulator units wide. On the corrected U-Maze, the start and goal cell centers are 8 units apart in XY, and the route around the wall takes 6 cell moves. For a sample in a wall cell, the evaluation metric uses the reachable adjacent cell closest to the goal. If there is no reachable neighbor, the code returns `-1`, which can appear in the logged minima.

`eval.csv` aggregates across the evaluation episodes. For statistics labeled “best,” a smaller distance is better.

| Column | What it records |
| --- | --- |
| `goal_dist_min_mean`, `goal_dist_min_best` | Mean and best of each episode’s closest XY distance |
| `goal_dist_final_mean` | Mean of the final XY distances |
| `maze_cells_min_mean`, `maze_cells_min_best` | Mean and best of each episode’s minimum maze distance |

Each evaluation saves `trajectories/eval_<step:07d>.npz`, for example `eval_0010000.npz` at 10k steps. The arrays are `xy` (concatenated XY points), `lengths` (points per episode, including reset), and `goals` (one XY pair per episode). Use `load_traces` to split the file into episodes. `plot_goal_progress(run_dir, get_spec(env_key).maze)` plots the maze-distance curves and overlays trajectories colored by evaluation step. [Trajectory writer](../src/saclab/training/logger.py) · [Plot function](../src/saclab/analysis/plots.py) · [Logging tests](../tests/test_goal_tracking.py)

## Reward definitions

- **Sparse reward.** The environment gives `0` on a non-goal step and `+1` on reaching the goal. This is the evaluation reward for both training runs.
- **Penalty reward (`antmaze_umaze`, `antmaze_medium`).** The critic uses `r − 1` in the TD target, set by `sac.reward_shift = -1`. The resulting reward term is `−1` on a non-goal step and `0` on reaching the goal. Online and offline replay store the original sparse rewards, and the critic applies the shift after sampling. [TD target](../src/saclab/core/losses.py)
- **Maze distance reward (`antmaze_umaze_distance`).** This online SAC task stores the negative shortest-path distance in cells from the **post-action** position to the goal cell, with `sac.reward_shift = 0`. A wall or unreachable cell costs one cell more than the longest reachable distance. This reward changes the training objective. `distance_return_mean` and `distance_return_std` summarize each evaluation episode’s undiscounted sum of these step rewards. [Task registry](../src/saclab/envs/registry.py) · [Training loop](../src/saclab/training/trainer.py)

`return_mean` and `return_std` summarize the sparse return. `success_rate` is the fraction of episodes that reach the goal. The ant succeeds when its torso is within 0.45 simulator units of the goal. Reaching the goal cell can give a maze distance of zero at a larger XY distance.
