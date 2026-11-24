"""D_πo a partir dos arquivos HDF5 originais do D4RL v2 (Fu et al., 2020).

O D4RL não é mais distribuído pelos autores; usamos o espelho `imone/D4RL` no HuggingFace,
que guarda os mesmos arquivos `<env>_medium-v2.hdf5` usados por TD3+BC e TD7.
"""

from __future__ import annotations

import numpy as np

from saclab.data.replay_buffer import ReplayBuffer

HF_REPO = "imone/D4RL"


def load_d4rl(name: str, success_threshold: float, seed: int = 0) -> tuple[ReplayBuffer, dict]:
    import h5py
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(HF_REPO, f"{name}.hdf5", repo_type="dataset")
    with h5py.File(path, "r") as f:
        arrays = {
            "obs": f["observations"][:],
            "action": f["actions"][:],
            "reward": f["rewards"][:],
            "next_obs": f["next_observations"][:],
            # Timeouts não são terminais: o bootstrap continua no corte por limite de tempo.
            "terminated": f["terminals"][:].astype(bool),
        }
        episode_end = arrays["terminated"] | f["timeouts"][:].astype(bool)
    buffer = ReplayBuffer.from_arrays(arrays, seed=seed)
    returns = np.array(
        [seg.sum() for seg in np.split(arrays["reward"], np.where(episode_end)[0] + 1) if len(seg)]
    )
    stats = {
        "source": f"d4rl:{name}",
        "episodes": len(returns),
        "transitions": len(buffer),
        "return_mean": float(returns.mean()),
        "return_std": float(returns.std()),
        "success_rate": float(np.mean(returns >= success_threshold)),
        "scenarios": ["default"],
    }
    return buffer, stats
