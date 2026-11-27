from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from saclab.envs.maze import EpisodeTrace, save_traces

STREAMS = ("eval", "episodes", "updates", "events")


class RunLogger:
    """Guarda métricas em memória e, se houver out_dir, grava um CSV por stream."""

    def __init__(self, out_dir: str | Path | None = None, verbose: bool = False):
        self.out_dir = Path(out_dir) if out_dir is not None else None
        self.verbose = verbose
        self.rows: dict[str, list[dict[str, Any]]] = {s: [] for s in STREAMS}
        self._files: dict[str, Any] = {}
        self._writers: dict[str, csv.DictWriter] = {}
        if self.out_dir is not None:
            self.out_dir.mkdir(parents=True, exist_ok=True)

    def log_config(self, config: dict[str, Any]) -> None:
        if self.out_dir is not None:
            (self.out_dir / "config.json").write_text(json.dumps(config, indent=2))

    def _write(self, stream: str, row: dict[str, Any]) -> None:
        self.rows[stream].append(row)
        if self.out_dir is None:
            return
        if stream not in self._writers:
            f = open(self.out_dir / f"{stream}.csv", "w", newline="")  # noqa: SIM115
            writer = csv.DictWriter(f, fieldnames=list(row), extrasaction="ignore")
            writer.writeheader()
            self._files[stream], self._writers[stream] = f, writer
        self._writers[stream].writerow(row)
        self._files[stream].flush()

    def log_eval(self, **row: Any) -> None:
        self._write("eval", row)
        if self.verbose:
            print(
                f"[eval] step={row['env_step']:>7} return={row['return_mean']:8.1f} "
                f"± {row['return_std']:6.1f} success={row['success_rate']:.2f} phase={row['phase']}"
            )

    def log_traces(self, env_step: int, traces: list[EpisodeTrace]) -> None:
        """XY das trajetórias de uma avaliação em trajectories/eval_<passo>.npz (AntMaze)."""
        if self.out_dir is None:
            return
        out = self.out_dir / "trajectories"
        out.mkdir(exist_ok=True)
        save_traces(out / f"eval_{env_step:07d}.npz", traces)

    def log_episode(self, **row: Any) -> None:
        self._write("episodes", row)

    def log_update(self, **row: Any) -> None:
        self._write("updates", row)

    def log_event(self, **row: Any) -> None:
        self._write("events", row)
        if self.verbose:
            print(f"[event] step={row['env_step']:>7} {row['event']} {row.get('detail', '')}")

    def row_counts(self) -> dict[str, int]:
        return {k: len(v) for k, v in self.rows.items()}

    def restore(self, counts: dict[str, int]) -> None:
        """Retomada: mantém só as linhas gravadas até o checkpoint e reabre os CSVs para continuar."""
        if self.out_dir is None:
            return
        for stream, n in counts.items():
            path = self.out_dir / f"{stream}.csv"
            if not path.exists():
                continue
            if n == 0:
                path.unlink()
                continue
            with open(path, newline="") as f:
                rows = list(csv.DictReader(f))[:n]
            self.rows[stream] = []
            self._files.pop(stream, None)
            self._writers.pop(stream, None)
            for row in rows:
                self._write(stream, row)

    def mark_done(self, summary: dict[str, Any]) -> None:
        if self.out_dir is not None:
            (self.out_dir / "done").write_text(json.dumps(summary, indent=2))

    def close(self) -> None:
        for f in self._files.values():
            f.close()
        self._files.clear()
        self._writers.clear()
