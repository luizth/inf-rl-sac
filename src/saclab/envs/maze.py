"""Geometria do AntMaze: posição do agente, distância ao objetivo e distância pelo labirinto.

A observação achatada do AntMaze começa por `achieved_goal` (XY do torso, igual a `qpos[:2]`) e
`desired_goal` (XY do objetivo): o Dict ordena as chaves e o `FlattenObservation` segue essa ordem.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

CELL_SIZE = 4.0  # maze_size_scaling padrão do AntMaze no Gymnasium-Robotics


def split_xy_goal(obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    obs = np.asarray(obs)
    return obs[..., 0:2], obs[..., 2:4]


@dataclass(frozen=True)
class MazeGeometry:
    """Mapa do Gymnasium-Robotics: linha 0 no topo (+y), origem no centro do mapa."""

    maze_map: Sequence[Sequence[int | str]]
    cell_size: float = CELL_SIZE
    _free: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        free = np.array([[c != 1 for c in row] for row in self.maze_map], dtype=bool)
        object.__setattr__(self, "_free", free)

    @property
    def shape(self) -> tuple[int, int]:
        return self._free.shape

    def wall_cells(self) -> list[tuple[int, int]]:
        return [tuple(c) for c in np.argwhere(~self._free).tolist()]

    def cell_of(self, xy: np.ndarray) -> tuple[int, int]:
        h, w = self.shape
        i = int(np.floor((h * self.cell_size / 2 - xy[1]) / self.cell_size))
        j = int(np.floor((xy[0] + w * self.cell_size / 2) / self.cell_size))
        return min(max(i, 0), h - 1), min(max(j, 0), w - 1)

    def cell_center(self, cell: tuple[int, int]) -> np.ndarray:
        h, w = self.shape
        i, j = cell
        return np.array(
            [
                (j + 0.5) * self.cell_size - w * self.cell_size / 2,
                h * self.cell_size / 2 - (i + 0.5) * self.cell_size,
            ]
        )

    def cell_distances(self, goal_cell: tuple[int, int]) -> np.ndarray:
        """Distância em células (BFS, 4 vizinhos) de cada célula livre até `goal_cell`; -1 se inacessível."""
        dist = np.full(self.shape, -1, dtype=int)
        dist[goal_cell] = 0
        queue = deque([goal_cell])
        while queue:
            i, j = queue.popleft()
            for ni, nj in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                inside = 0 <= ni < self.shape[0] and 0 <= nj < self.shape[1]
                if inside and self._free[ni, nj] and dist[ni, nj] < 0:
                    dist[ni, nj] = dist[i, j] + 1
                    queue.append((ni, nj))
        return dist

    def maze_cells_to_goal(self, xy: np.ndarray, goal: np.ndarray) -> np.ndarray:
        """Células que faltam até o objetivo pelo labirinto, para cada ponto de uma trajetória.

        Um torso encostado numa parede pode cair na célula da parede: vale a célula livre vizinha
        mais próxima do objetivo.
        """
        dist = self.cell_distances(self.cell_of(goal))
        out = np.empty(len(xy), dtype=int)
        for k, p in enumerate(np.atleast_2d(xy)):
            i, j = self.cell_of(p)
            if dist[i, j] >= 0:
                out[k] = dist[i, j]
                continue
            near = [
                dist[ni, nj]
                for ni, nj in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1))
                if 0 <= ni < self.shape[0] and 0 <= nj < self.shape[1] and dist[ni, nj] >= 0
            ]
            out[k] = min(near) if near else -1
        return out

    def distance_rewards(self, xy: np.ndarray, goal: np.ndarray) -> np.ndarray:
        """Recompensa por posição após a ação, em células pelo caminho até o objetivo."""
        dist = self.cell_distances(self.cell_of(goal))
        cells = np.array([self.cell_of(point) for point in xy], dtype=int).reshape(-1, 2)
        steps = dist[cells[:, 0], cells[:, 1]]
        # Uma parede nunca deve virar atalho ou gerar recompensa positiva pelo sentinela -1.
        return -np.where(steps >= 0, steps, dist.max() + 1)


@dataclass
class EpisodeTrace:
    xy: np.ndarray  # (T, 2), inclui a observação do reset
    goal: np.ndarray  # (2,)

    def goal_distances(self) -> np.ndarray:
        return np.linalg.norm(self.xy - self.goal, axis=1)


def summarize_traces(traces: Sequence[EpisodeTrace], maze: MazeGeometry) -> dict[str, float]:
    """Colunas extras do eval.csv: progresso mensurável mesmo com sucesso zero."""
    min_dist = [t.goal_distances().min() for t in traces]
    final_dist = [t.goal_distances()[-1] for t in traces]
    min_cells = [maze.maze_cells_to_goal(t.xy, t.goal).min() for t in traces]
    return {
        "goal_dist_min_mean": float(np.mean(min_dist)),
        "goal_dist_min_best": float(np.min(min_dist)),
        "goal_dist_final_mean": float(np.mean(final_dist)),
        "maze_cells_min_mean": float(np.mean(min_cells)),
        "maze_cells_min_best": int(np.min(min_cells)),
    }


def save_traces(path, traces: Sequence[EpisodeTrace]) -> None:
    """Um .npz por avaliação: XY concatenados, comprimento de cada episódio e objetivo."""
    np.savez_compressed(
        path,
        xy=np.concatenate([t.xy for t in traces]).astype(np.float32),
        lengths=np.array([len(t.xy) for t in traces], dtype=np.int32),
        goals=np.stack([t.goal for t in traces]).astype(np.float32),
    )


def load_traces(path) -> list[EpisodeTrace]:
    with np.load(path) as f:
        parts = np.split(f["xy"], np.cumsum(f["lengths"])[:-1])
        return [EpisodeTrace(xy, g) for xy, g in zip(parts, f["goals"], strict=True)]
