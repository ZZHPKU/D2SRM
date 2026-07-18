from __future__ import annotations

import pytest

from neural_j.trainer.run_spec import RunSpec, run_spec_from_mapping, validate_run_spec


def test_run_spec_mapping_is_strict_and_round_trips():
    raw = RunSpec(
        mode="resume",
        model_init_seed=17,
        checkpoint_frequency=25,
        parent_checkpoint="parent.pt",
        output_dir="resume/run",
    ).to_dict()

    assert run_spec_from_mapping(raw).to_dict() == raw

    with pytest.raises(ValueError, match="unsupported run mode"):
        run_spec_from_mapping({**raw, "mode": "fork"})

    raw.pop("model_init_seed")
    with pytest.raises(ValueError, match="model_init_seed"):
        run_spec_from_mapping(raw)
def test_fresh_run_rejects_parent_checkpoint():
    with pytest.raises(ValueError, match="fresh runs"):
        validate_run_spec(RunSpec(parent_checkpoint="parent.pt"))
