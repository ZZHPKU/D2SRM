import pytest
import pytest
import torch

from neural_j.sampler.brownian import BrownianSampler


def test_brownian_sampler_shapes_recurrence_and_grad_state():
    dtype = torch.float64
    x0 = torch.tensor([1.0, -2.0, 0.5], dtype=dtype)
    sampler = BrownianSampler(
        x0=x0,
        T=0.6,
        N=3,
        train_device_batch_size=8,
        val_device_batch_size=8,
        train_seed=11,
        val_seed=12,
        device=torch.device("cpu"),
        dtype=dtype,
    )

    batch = sampler.sample_train_batch()

    assert batch.dW.shape == (8, 3, 3)
    assert batch.X.shape == (8, 4, 3)
    assert torch.allclose(batch.X[:, 0, :], x0.expand(8, 3))
    assert torch.allclose(batch.X[:, 1:, :], batch.X[:, :-1, :] + batch.dW)
    assert not batch.dW.requires_grad
    assert not batch.X.requires_grad
    assert batch.dW.device.type == "cpu"


def test_brownian_sampler_seed_independence_and_reproducibility():
    dtype = torch.float64
    x0 = torch.zeros(2, dtype=dtype)
    kwargs = dict(
        x0=x0,
        T=1.0,
        N=4,
        train_device_batch_size=5,
        val_device_batch_size=5,
        train_seed=21,
        val_seed=22,
        device=torch.device("cpu"),
        dtype=dtype,
    )
    sampler_a = BrownianSampler(**kwargs)
    sampler_b = BrownianSampler(**kwargs)

    train_a = sampler_a.sample_train_batch()
    train_b = sampler_b.sample_train_batch()
    val_a = sampler_a.sample_val_batch()

    assert torch.allclose(train_a.dW, train_b.dW)
    assert not torch.allclose(train_a.dW, val_a.dW)


def test_brownian_sampler_statistics_smoke():
    dtype = torch.float64
    x0 = torch.zeros(2, dtype=dtype)
    sampler = BrownianSampler(
        x0=x0,
        T=1.0,
        N=4,
        train_device_batch_size=4096,
        val_device_batch_size=4,
        train_seed=31,
        val_seed=32,
        device=torch.device("cpu"),
        dtype=dtype,
    )
    batch = sampler.sample_train_batch()
    h = batch.h
    samples = batch.dW.reshape(-1, 2)
    assert abs(float(samples.mean())) < 0.02
    assert abs(float(samples.var(unbiased=True) - h)) < 0.03
    cov = torch.cov(samples.T)
    assert abs(float(cov[0, 1])) < 0.02


def test_brownian_batch_slice_uses_half_open_bounds_and_rejects_invalid_ranges():
    sampler = BrownianSampler(
        x0=torch.zeros(2, dtype=torch.float64),
        T=1.0,
        N=2,
        train_device_batch_size=5,
        val_device_batch_size=5,
        train_seed=41,
        val_seed=42,
        device=torch.device("cpu"),
        dtype=torch.float64,
    )
    batch = sampler.sample_train_batch()
    sub = batch.slice(1, 4)
    assert sub.batch_size == 3
    assert torch.equal(sub.dW, batch.dW[1:4])
    assert torch.equal(sub.X, batch.X[1:4])
    for start, end in [(-1, 1), (0, 0), (3, 2), (0, 6)]:
        with pytest.raises(ValueError):
            batch.slice(start, end)


def test_brownian_batch_to_converts_all_path_tensors_and_preserves_metadata():
    sampler = BrownianSampler(
        x0=torch.zeros(2, dtype=torch.float64),
        T=1.0,
        N=2,
        train_device_batch_size=3,
        val_device_batch_size=3,
        train_seed=43,
        val_seed=44,
        device=torch.device("cpu"),
        dtype=torch.float64,
    )
    batch = sampler.sample_val_batch()

    converted = batch.to(device=torch.device("cpu"), dtype=torch.float32)

    assert converted.dW.dtype == torch.float32
    assert converted.X.dtype == torch.float32
    assert converted.t.dtype == torch.float32
    assert converted.h == batch.h
    assert converted.batch_size == batch.batch_size
    assert converted.N == batch.N
    assert converted.d == batch.d
    assert converted.seed_info == batch.seed_info
    assert converted.seed_info is not batch.seed_info


def test_brownian_sampler_uses_device_defaults_and_explicit_microbatch_size():
    sampler = BrownianSampler(
        x0=torch.zeros(2, dtype=torch.float64),
        T=1.0,
        N=2,
        train_device_batch_size=5,
        val_device_batch_size=7,
        train_seed=41,
        val_seed=42,
        device=torch.device("cpu"),
        dtype=torch.float64,
    )

    assert sampler.train_device_batch_size == 5
    assert sampler.val_device_batch_size == 7
    assert sampler.sample_train_batch().batch_size == 5
    assert sampler.sample_val_batch().batch_size == 7
    assert sampler.sample_train_batch(batch_size=3).batch_size == 3
    assert sampler.sample_val_batch(batch_size=2).batch_size == 2


def test_brownian_sampler_rejects_nonpositive_sizes():
    kwargs = dict(
        x0=torch.zeros(2, dtype=torch.float64),
        T=1.0,
        N=2,
        train_device_batch_size=5,
        val_device_batch_size=7,
        train_seed=51,
        val_seed=52,
        device=torch.device("cpu"),
        dtype=torch.float64,
    )
    sampler = BrownianSampler(**kwargs)

    with pytest.raises(ValueError, match="positive"):
        sampler.sample_train_batch(batch_size=0)
    with pytest.raises(ValueError, match="positive"):
        sampler.sample_val_batch(batch_size=-1)

    with pytest.raises(ValueError, match="positive"):
        BrownianSampler(**{**kwargs, "train_device_batch_size": 0})
    with pytest.raises(ValueError, match="positive"):
        BrownianSampler(**{**kwargs, "val_device_batch_size": 0})


def test_sequential_microbatch_sampling_is_reproducible_for_a_fixed_split():
    kwargs = dict(
        x0=torch.zeros(2, dtype=torch.float64),
        T=1.0,
        N=3,
        train_device_batch_size=4,
        val_device_batch_size=4,
        train_seed=61,
        val_seed=62,
        device=torch.device("cpu"),
        dtype=torch.float64,
    )
    sampler_a = BrownianSampler(**kwargs)
    sampler_b = BrownianSampler(**kwargs)

    for size in (4, 4, 2):
        batch_a = sampler_a.sample_train_batch(batch_size=size)
        batch_b = sampler_b.sample_train_batch(batch_size=size)
        assert torch.allclose(batch_a.dW, batch_b.dW)
