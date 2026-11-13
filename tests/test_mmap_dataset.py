"""MmapOfflineBuffer: mesmas amostras que o ReplayBuffer com as mesmas transições e semente."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from saclab.data.mmap_dataset import Episode, MmapOfflineBuffer, write_mmap_dataset
from saclab.data.replay_buffer import ReplayBuffer
from saclab.data.samplers import SymmetricSampler

FIELDS = ("obs", "action", "reward", "next_obs", "terminated")


def make_episodes(n_episodes=7, obs_dim=5, act_dim=3, seed=0):
    rng = np.random.default_rng(seed)
    episodes = []
    for e in range(n_episodes):
        t = int(rng.integers(1, 30))
        episodes.append(
            Episode(
                observations=rng.normal(size=(t + 1, obs_dim)),  # float64, como no Minari
                actions=rng.uniform(-1, 1, size=(t, act_dim)),
                rewards=rng.normal(size=t),
                terminations=np.r_[np.zeros(t - 1, bool), e % 2 == 0],
            )
        )
    return episodes


def replay_buffer_from(episodes, seed):
    """Mesma montagem do `load_minari` original."""
    arrays = {
        "obs": np.concatenate([ep.observations[:-1] for ep in episodes]),
        "action": np.concatenate([ep.actions for ep in episodes]),
        "reward": np.concatenate([ep.rewards for ep in episodes]),
        "next_obs": np.concatenate([ep.observations[1:] for ep in episodes]),
        "terminated": np.concatenate([ep.terminations for ep in episodes]),
    }
    return ReplayBuffer.from_arrays(arrays, seed=seed)


def write(tmp_path, episodes):
    path = tmp_path / "ds"
    n = sum(len(ep.rewards) for ep in episodes)
    obs_dim, act_dim = episodes[0].observations.shape[1], episodes[0].actions.shape[1]
    returns = write_mmap_dataset(path, iter(episodes), n, len(episodes), obs_dim, act_dim)
    return path, returns


def assert_same_samples(a, b, n_calls=5, batch=64):
    for _ in range(n_calls):
        x, y = a.sample(batch), b.sample(batch)
        for f in FIELDS:
            tx, ty = getattr(x, f), getattr(y, f)
            assert tx.dtype == ty.dtype == torch.float32, f
            assert torch.equal(tx, ty), f


def test_mmap_matches_replay_buffer(tmp_path):
    episodes = make_episodes()
    path, returns = write(tmp_path, episodes)
    mm = MmapOfflineBuffer.load(path, seed=123)
    rb = replay_buffer_from(episodes, seed=123)

    assert len(mm) == len(rb)
    assert isinstance(mm.obs, np.memmap)
    np.testing.assert_allclose(returns, [ep.rewards.sum() for ep in episodes])
    for f in FIELDS:
        np.testing.assert_array_equal(mm.arrays()[f], rb.arrays()[f])
    assert_same_samples(mm, rb)


def test_next_obs_never_crosses_episodes(tmp_path):
    episodes = make_episodes()
    path, _ = write(tmp_path, episodes)
    mm = MmapOfflineBuffer.load(path)
    # A linha final de cada episódio só aparece como next_obs, nunca como obs.
    last_rows = np.cumsum([len(ep.observations) for ep in episodes]) - 1
    assert not np.isin(mm.obs_index, last_rows).any()
    assert len(mm.obs) == len(mm) + len(episodes)


def test_symmetric_sampler_accepts_mmap(tmp_path):
    path, _ = write(tmp_path, make_episodes())
    online = ReplayBuffer(10, 5, 3)
    online.add(np.zeros(5), np.zeros(3), 0.0, np.zeros(5), False)
    batch = SymmetricSampler(online, MmapOfflineBuffer.load(path), 4, 4).sample()
    assert len(batch) == 8 and batch.obs.shape == (8, 5)


def test_write_rejects_wrong_counts_and_leaves_nothing(tmp_path):
    episodes = make_episodes()
    n = sum(len(ep.rewards) for ep in episodes)
    with pytest.raises(ValueError):
        write_mmap_dataset(tmp_path / "ds", iter(episodes), n + 1, len(episodes), 5, 3)
    assert list(tmp_path.iterdir()) == []


def test_load_or_collect_uses_mmap_for_humanoid(tmp_path, monkeypatch):
    from saclab.data import datasets, minari_dataset
    from saclab.envs.registry import get_spec

    spec = get_spec("humanoid")
    episodes = make_episodes()

    def fake_convert(dataset_id, path, threshold):
        returns = write_mmap_dataset(
            path, iter(episodes), sum(len(e.rewards) for e in episodes), len(episodes), 5, 3
        )
        return {"episodes": len(returns), "return_mean": float(returns.mean())}

    monkeypatch.setattr(minari_dataset, "convert_minari_mmap", fake_convert)
    buf = datasets.load_or_collect(spec, None, 0, root=tmp_path)
    assert isinstance(buf, MmapOfflineBuffer)
    path = datasets.dataset_path(spec, None, 0, tmp_path)
    assert path.is_dir() and path.name == "minari_mujoco_humanoid_medium-v0"
    assert datasets.dataset_stats(spec, None, 0, tmp_path)["episodes"] == len(episodes)
    # Segunda chamada lê do disco, sem converter de novo.
    monkeypatch.setattr(minari_dataset, "convert_minari_mmap", None)
    assert len(datasets.load_or_collect(spec, None, 0, root=tmp_path)) == len(buf)


def _minari_local(dataset_id):
    try:
        import minari
    except ImportError:
        return None
    root = Path(minari.storage.get_dataset_path(dataset_id))
    return root if root.exists() else None


@pytest.mark.skipif(
    _minari_local("mujoco/hopper/medium-v0") is None,
    reason="dataset Minari Hopper não baixado (saclab collect --env hopper)",
)
def test_hopper_minari_mmap_matches_replay_buffer(tmp_path):
    from saclab.data.minari_dataset import convert_minari_mmap, load_minari

    rb, stats_rb = load_minari("mujoco/hopper/medium-v0", 1_000.0, seed=7)
    stats_mm = convert_minari_mmap("mujoco/hopper/medium-v0", tmp_path / "hopper", 1_000.0)
    mm = MmapOfflineBuffer.load(tmp_path / "hopper", seed=7)
    assert json.dumps(stats_mm, sort_keys=True) == json.dumps(stats_rb, sort_keys=True)
    assert len(mm) == len(rb)
    assert_same_samples(mm, rb, n_calls=20, batch=512)
