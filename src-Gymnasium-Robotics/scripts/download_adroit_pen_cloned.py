from __future__ import annotations

import argparse
import os
from pathlib import Path

import minari
import numpy as np

DATASET_ID = "D4RL/pen/cloned-v2"
OBSERVATION_DIM = 45
ACTION_DIM = 24


def convert_dataset(dataset: minari.MinariDataset, output_path: Path) -> dict[str, object]:
    total_steps = dataset.total_steps
    observations = np.empty((total_steps, OBSERVATION_DIM), dtype=np.float32)
    next_observations = np.empty_like(observations)
    actions = np.empty((total_steps, ACTION_DIM), dtype=np.float32)
    rewards = np.empty(total_steps, dtype=np.float32)
    terminals = np.empty(total_steps, dtype=np.bool_)
    timeouts = np.empty(total_steps, dtype=np.bool_)

    offset = 0
    clipped_values = 0
    for episode in dataset.iterate_episodes():
        episode_steps = len(episode)
        stop = offset + episode_steps

        episode_observations = np.asarray(episode.observations)
        episode_actions = np.asarray(episode.actions)
        if episode_observations.shape != (episode_steps + 1, OBSERVATION_DIM):
            raise ValueError(
                f"episode {episode.id}: expected observations shape "
                f"{(episode_steps + 1, OBSERVATION_DIM)}, got {episode_observations.shape}"
            )
        if episode_actions.shape != (episode_steps, ACTION_DIM):
            raise ValueError(
                f"episode {episode.id}: expected actions shape "
                f"{(episode_steps, ACTION_DIM)}, got {episode_actions.shape}"
            )

        observations[offset:stop] = episode_observations[:-1]
        next_observations[offset:stop] = episode_observations[1:]
        clipped_values += int(np.count_nonzero((episode_actions < -1.0) | (episode_actions > 1.0)))
        actions[offset:stop] = np.clip(episode_actions, -1.0, 1.0)
        rewards[offset:stop] = episode.rewards
        terminals[offset:stop] = episode.terminations
        timeouts[offset:stop] = episode.truncations
        offset = stop

    if offset != total_steps:
        raise RuntimeError(f"expected {total_steps} transitions, converted {offset}")

    dones = terminals | timeouts
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        # ReplayBuffer keys consumed by adroit_pen_sac.trainer.load_offline_buffer.
        obs=observations,
        action=actions,
        reward=rewards,
        next_obs=next_observations,
        terminated=terminals.astype(np.float32),
        # Explicit D4RL-style transition keys retained for inspection/reuse.
        observations=observations,
        actions=actions,
        rewards=rewards,
        next_observations=next_observations,
        terminals=terminals,
        timeouts=timeouts,
        dones=dones,
    )
    return {
        "dataset_id": dataset.id,
        "episodes": dataset.total_episodes,
        "transitions": total_steps,
        "clipped_action_values": clipped_values,
        "terminal_transitions": int(terminals.sum()),
        "timeout_transitions": int(timeouts.sum()),
        "done_transitions": int(dones.sum()),
        "output": str(output_path.resolve()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--minari-root",
        type=Path,
        default=Path("datasets/minari"),
        help="directory used by Minari for downloaded datasets",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("datasets/adroit_pen_cloned.npz"),
    )
    args = parser.parse_args()

    minari_root = args.minari_root.resolve()
    minari_root.mkdir(parents=True, exist_ok=True)
    os.environ["MINARI_DATASETS_PATH"] = str(minari_root)

    dataset = minari.load_dataset(DATASET_ID, download=True)
    summary = convert_dataset(dataset, args.output)
    summary["minari_path"] = str((minari_root / DATASET_ID).resolve())
    for key, value in summary.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
