"""AntMaze: distância ao objetivo e trajetórias XY registradas na avaliação."""

import csv

import numpy as np
import pytest

pytest.importorskip("gymnasium_robotics")

from saclab.analysis.plots import plot_goal_progress, save  # noqa: E402
from saclab.envs.maze import (  # noqa: E402
    EpisodeTrace,
    MazeGeometry,
    load_traces,
    save_traces,
    split_xy_goal,
)
from saclab.envs.registry import ANTMAZE_UMAZE_EVAL_MAP, get_spec  # noqa: E402
from saclab.method.presets import make_run_config  # noqa: E402
from saclab.training.factory import build_trainer  # noqa: E402


def test_maze_cells_follow_the_corridor_not_the_straight_line():
    maze = MazeGeometry(ANTMAZE_UMAZE_EVAL_MAP)
    start, goal = np.array([-4.0, -4.0]), np.array([-4.0, 4.0])
    assert maze.cell_of(start) == (3, 1) and maze.cell_of(goal) == (1, 1)
    # Em linha reta são 2 células (a do meio é parede); pelo U são 6.
    path = np.array([start, [4.0, -4.0], [4.0, 0.0], [4.0, 4.0], goal])
    np.testing.assert_array_equal(maze.maze_cells_to_goal(path, goal), [6, 4, 3, 2, 0])
    # Torso encostado na parede do meio: vale a célula livre vizinha.
    assert maze.maze_cells_to_goal(np.array([[-4.0, 0.5]]), goal)[0] == 0


def test_traces_roundtrip(tmp_path):
    traces = [EpisodeTrace(np.random.rand(n, 2).astype(np.float32), np.ones(2)) for n in (3, 5)]
    save_traces(tmp_path / "t.npz", traces)
    back = load_traces(tmp_path / "t.npz")
    assert [len(t.xy) for t in back] == [3, 5]
    np.testing.assert_allclose(back[1].xy, traces[1].xy)


def test_only_maze_envs_track_the_goal():
    assert get_spec("antmaze_umaze").maze is not None
    assert get_spec("antmaze_medium").maze is not None
    assert get_spec("hopper").maze is None


def test_eval_logs_goal_distances_and_trajectories(tmp_path):
    cfg = make_run_config(
        "antmaze_umaze",
        "sac",
        overrides={
            "train.total_steps": 700,
            "train.warmup_steps": 100,
            "train.eval_every": 700,
            "train.eval_episodes": 2,
            "train.batch_size": 16,
            "sac.actor_net.hidden_sizes": (16,),
            "sac.critic_net.hidden_sizes": (16,),
        },
    )
    build_trainer(cfg, tmp_path).train()

    with open(tmp_path / "eval.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    for row in rows:
        assert float(row["goal_dist_min_best"]) <= float(row["goal_dist_min_mean"])
        assert 0 <= float(row["maze_cells_min_best"]) <= 6
    files = sorted((tmp_path / "trajectories").glob("eval_*.npz"))
    assert [f.name for f in files] == ["eval_0000000.npz", "eval_0000700.npz"]
    traces = load_traces(files[0])
    assert len(traces) == 2 and all(len(t.xy) == 701 for t in traces)  # reset + 700 passos
    np.testing.assert_allclose(traces[0].xy[0], [-4.0, -4.0], atol=1.5)
    np.testing.assert_allclose(traces[0].goal, [-4.0, 4.0], atol=1.5)

    out = save(plot_goal_progress(tmp_path, get_spec("antmaze_umaze").maze), tmp_path / "goal.png")
    assert out.stat().st_size > 0


def test_distance_task_logs_sparse_success_and_uses_distance_in_replay(tmp_path):
    cfg = make_run_config(
        "antmaze_umaze_distance",
        "sac+layer_norm",
        profile="table3",
        overrides={"train.total_steps": 1, "train.eval_episodes": 1},
    )
    trainer = build_trainer(cfg, tmp_path)
    summary = trainer.train()
    maze = trainer.ctx.spec.maze
    start, wall, goal = np.array([[-4.0, -4.0], [-4.0, 0.0], [-4.0, 4.0]])
    np.testing.assert_array_equal(maze.distance_rewards(np.array([start, wall, goal]), goal),
                                  [-6, -7, 0])
    buffer = trainer.ctx.online_buffer
    xy, desired_goal = split_xy_goal(buffer.next_obs[0])
    assert cfg.sac.reward_shift == 0
    assert buffer.reward[0] == maze.distance_rewards(xy[None, :], desired_goal)[0] < 0

    trace, = load_traces(tmp_path / "trajectories/eval_0000001.npz")
    final = summary.final_eval
    assert final["return_mean"] == final["success_rate"]
    assert final["distance_return_mean"] == maze.distance_rewards(trace.xy[1:], trace.goal).sum()
