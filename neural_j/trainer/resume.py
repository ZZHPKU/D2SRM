from __future__ import annotations

import copy
from collections.abc import Mapping

from neural_j.trainer.config import SolverConfig
from neural_j.trainer.run_spec import RunSpec


def portable_config_mapping(
    cfg: SolverConfig | Mapping[str, object],
) -> dict[str, object]:
    mapping = (
        cfg.to_dict()
        if isinstance(cfg, SolverConfig)
        else copy.deepcopy(dict(cfg))
    )
    pde = mapping.get("pde")
    if isinstance(pde, Mapping) and pde.get("case_file") is not None:
        mapping["pde"] = {**pde, "case_file": "<frozen-case>"}
    return mapping


def _differing_paths(left: object, right: object, prefix: str = "") -> list[str]:
    if isinstance(left, dict) and isinstance(right, dict):
        result: list[str] = []
        for key in sorted(set(left) | set(right)):
            path = f"{prefix}.{key}" if prefix else key
            if key not in left or key not in right:
                result.append(path)
            else:
                result.extend(_differing_paths(left[key], right[key], path))
        return result
    if left != right:
        return [prefix or "<root>"]
    return []


def assert_resume_compatible(
    saved_cfg: SolverConfig,
    target_cfg: SolverConfig,
    *,
    saved_run_spec: RunSpec | None = None,
    target_run_spec: RunSpec | None = None,
) -> None:
    differing = _differing_paths(
        portable_config_mapping(saved_cfg),
        portable_config_mapping(target_cfg),
    )
    if differing:
        raise ValueError("resume configuration mismatch in: " + ", ".join(differing))
    if saved_run_spec is not None and target_run_spec is not None:
        if saved_run_spec.model_init_seed != target_run_spec.model_init_seed:
            raise ValueError("resume model_init_seed differs from the parent run")
        if saved_run_spec.checkpoint_frequency != target_run_spec.checkpoint_frequency:
            raise ValueError(
                "resume checkpoint_frequency differs from the parent run"
            )


__all__ = ["assert_resume_compatible", "portable_config_mapping"]
