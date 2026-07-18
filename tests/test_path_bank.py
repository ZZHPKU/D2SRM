from __future__ import annotations

import torch

from neural_j.evaluator.path_bank import (
    generate_union_grid_path_banks,
    load_path_bank,
)


def test_union_grid_path_banks_are_coupled_and_round_trip(tmp_path):
    artifacts = generate_union_grid_path_banks(
        tmp_path,
        split="validation",
        seed=17,
        path_count=4,
        d=2,
        T=1.0,
        x0=0.5,
        target_N=(2, 4),
        union_grid_N=4,
        path_chunk_size=2,
    )

    coarse, coarse_meta = load_path_bank(
        artifacts[2]["path"],
        expected_split="validation",
        expected_paths=4,
        expected_N=2,
        expected_d=2,
        expected_T=1.0,
    )
    fine, fine_meta = load_path_bank(
        artifacts[4]["path"],
        expected_split="validation",
        expected_paths=4,
        expected_N=4,
        expected_d=2,
        expected_T=1.0,
    )

    assert torch.equal(coarse.dW, fine.dW.reshape(4, 2, 2, 2).sum(dim=2))
    assert torch.allclose(coarse.X[:, 1:] - coarse.X[:, :-1], coarse.dW)
    assert coarse_meta["data_sha256"] != fine_meta["data_sha256"]
    assert coarse_meta["union_grid_N"] == 4
