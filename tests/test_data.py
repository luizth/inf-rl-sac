import numpy as np
import pytest

from saclab.data.replay_buffer import ReplayBuffer
from saclab.data.samplers import SymmetricSampler, UniformSampler


def filled(n, value, capacity=None):
    buf = ReplayBuffer(capacity or n, 2, 1, seed=0)
    for i in range(n):
        buf.add(np.full(2, value), np.full(1, value), float(value), np.full(2, value), i % 7 == 0)
    return buf


def test_ring_buffer_overwrites_oldest():
    buf = ReplayBuffer(3, 1, 1)
    for i in range(5):
        buf.add([i], [0], i, [i + 1], False)
    assert len(buf) == 3
    assert sorted(buf.arrays()["reward"].tolist()) == [2, 3, 4]
    assert buf.arrays()["reward"].tolist() == [2, 3, 4]


def test_sample_shapes_and_dtypes():
    batch = filled(10, 1.0).sample(4)
    assert batch.obs.shape == (4, 2) and batch.action.shape == (4, 1)
    assert batch.reward.shape == (4,) and batch.terminated.shape == (4,)
    assert len(batch) == 4


def test_symmetric_sampler_is_half_and_half():
    online, offline = filled(50, 1.0), filled(50, -1.0)
    batch = SymmetricSampler(online, offline, 8, 8).sample()
    assert len(batch) == 16
    assert (batch.reward == 1.0).sum() == 8 and (batch.reward == -1.0).sum() == 8


def test_symmetric_sampler_uses_offline_when_online_empty():
    online = ReplayBuffer(10, 2, 1)
    batch = SymmetricSampler(online, filled(20, -1.0), 4, 4).sample()
    assert len(batch) == 8 and (batch.reward == -1.0).all()


def test_uniform_sampler():
    assert len(UniformSampler(filled(10, 0.0), 5).sample()) == 5


def test_save_load_merge(tmp_path):
    a, b = filled(5, 1.0), filled(3, 2.0)
    a.save(tmp_path / "a.npz")
    loaded = ReplayBuffer.load(tmp_path / "a.npz")
    assert len(loaded) == 5
    np.testing.assert_array_equal(loaded.arrays()["terminated"], a.arrays()["terminated"])
    merged = loaded.merge(b)
    assert len(merged) == 8
    assert merged.arrays()["reward"].tolist() == [1.0] * 5 + [2.0] * 3


def test_from_arrays_with_extra_capacity_accepts_new_data():
    buf = ReplayBuffer.from_arrays(filled(4, 1.0).arrays(), capacity=10)
    buf.add(np.zeros(2), np.zeros(1), 0.0, np.zeros(2), False)
    assert len(buf) == 5


@pytest.mark.parametrize("n", [1, 3])
def test_terminated_is_stored(n):
    buf = filled(n, 0.0)
    assert buf.arrays()["terminated"][0] == 1.0
