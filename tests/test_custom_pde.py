from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
import torch

from d2srm.derivative_backend.outputs import DerivativeBundle
from d2srm.pde.custom_pde import (
    CustomPDESpec,
    build_custom_problem,
    load_problem_spec,
    save_problem_spec,
)
from d2srm.trainer.config import load_global_config
from d2srm.trainer.experiment import validate_solver_config
from d2srm.trainer.run_spec import RunSpec
from scripts.custom_pde.plot_diagnostics import plot_diagnostics
from scripts.custom_pde.plot_solution_slice import plot_solution_slice
from scripts.custom_pde.solve import (
    _parser,
    _problem_spec,
    _run_spec,
    _solver_config,
    main as solve_main,
)


ROOT = Path(__file__).parents[1]


def test_custom_pde_cli_omissions_retain_source_defaults(tmp_path):
    output = (tmp_path / "run").resolve()
    args = _parser().parse_args(["--output", str(output)])

    assert _problem_spec(args) == CustomPDESpec()
    assert _solver_config(args).to_dict() == load_global_config(
        ROOT / "configs/default.yaml"
    ).to_dict()
    assert _run_spec(args, output) == RunSpec(output_dir=str(output))


def test_custom_pde_cli_explicit_values_override_only_selected_defaults(tmp_path):
    output = (tmp_path / "run").resolve()
    args = _parser().parse_args(
        [
            "--output",
            str(output),
            "--dimension",
            "3",
            "--device",
            "cpu",
            "--dtype",
            "float64",
            "--grid-steps",
            "7",
            "--train-steps",
            "9",
            "--checkpoint-frequency",
            "3",
            "--model-seed",
            "17",
        ]
    )

    spec = _problem_spec(args)
    assert spec == CustomPDESpec(d=3, x0=(0.0, 0.0, 0.0))
    cfg = _solver_config(args)
    assert cfg.runtime.device == "cpu"
    assert cfg.runtime.dtype == "float64"
    assert cfg.grid.N == 7
    assert cfg.train.steps == 9
    assert cfg.model.mode == "time_layers"
    assert cfg.model.space_time_ansatz == "plain"
    assert cfg.sampler.global_batch_size == 64
    assert _run_spec(args, output) == RunSpec(
        output_dir=str(output),
        checkpoint_frequency=3,
        model_init_seed=17,
    )


@pytest.mark.parametrize(
    (
        "workload",
        "model_mode",
        "ansatz",
        "terminal_mode",
        "lambda_E",
        "lambda_G",
    ),
    [
        ("tl_exact", "time_layers", "plain", "exact_terminal", 0.0, 0.0),
        ("st_plain_exact", "space_time", "plain", "exact_terminal", 0.0, 0.0),
        ("st_network", "space_time", "plain", "network_terminal", 1.0, 1.0),
        ("st_hard", "space_time", "hard_terminal", "exact_terminal", 0.0, 0.0),
    ],
)
def test_custom_pde_workload_selects_atomic_model_and_loss_preset(
    tmp_path,
    workload,
    model_mode,
    ansatz,
    terminal_mode,
    lambda_E,
    lambda_G,
):
    args = _parser().parse_args(
        [
            "--output",
            str(tmp_path / workload),
            "--workload",
            workload,
            "--device",
            "cpu",
            "--hidden-layers",
            "2",
            "--width",
            "7",
        ]
    )
    cfg = _solver_config(args)

    assert cfg.model.mode == model_mode
    assert cfg.model.space_time_ansatz == ansatz
    assert cfg.model.hidden_layers == 2
    assert cfg.model.width == 7
    assert cfg.loss.terminal_mode == terminal_mode
    assert cfg.loss.lambda_E == lambda_E
    assert cfg.loss.lambda_G == lambda_G
    if workload == "tl_exact":
        assert cfg.model.initial_layer_mode == "fixed_jet"

    pde, _ = build_custom_problem(
        CustomPDESpec(),
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    validate_solver_config(cfg, pde=pde)


def test_custom_pde_spec_round_trip_and_fingerprint(tmp_path):
    spec = CustomPDESpec(
        d=3,
        T=0.75,
        x0=(0.0, 0.25, -0.5),
        trace_abs_coefficient=0.15,
        phase_offset=-0.2,
    )
    path = save_problem_spec(spec, tmp_path / "problem_spec.json")
    assert load_problem_spec(path) == spec

    pde, oracle = build_custom_problem(
        spec,
        device=torch.device("cpu"),
        dtype=torch.float64,
    )
    changed, _ = build_custom_problem(
        CustomPDESpec(
            d=3,
            T=0.75,
            x0=(0.0, 0.25, -0.5),
            trace_abs_coefficient=0.2,
            phase_offset=-0.2,
        ),
        device=torch.device("cpu"),
        dtype=torch.float64,
    )
    assert oracle.problem_fingerprint == pde.fingerprint()
    assert changed.fingerprint() != pde.fingerprint()

    raw = spec.to_dict()
    raw["unexpected"] = 1
    with pytest.raises(ValueError, match="unknown fields"):
        CustomPDESpec.from_mapping(raw)


def test_custom_pde_exact_solution_satisfies_the_equation_and_terminal_contract():
    spec = CustomPDESpec()
    pde, oracle = build_custom_problem(
        spec,
        device=torch.device("cpu"),
        dtype=torch.float64,
    )
    x = torch.randn(5, spec.d, dtype=torch.float64, requires_grad=True)
    t = torch.linspace(0.0, spec.T, 5, dtype=torch.float64)
    value = oracle.exact_u(t, x)
    hessian = oracle.exact_hessian_u(t, x)
    trace = torch.diagonal(hessian, dim1=-2, dim2=-1).sum(dim=-1)
    nonlinearity = pde.nonlinearity(
        t,
        x,
        value,
        DerivativeBundle(
            y=value,
            grad_x=None,
            d1_delta=None,
            d2_delta=None,
            diag_hessian=None,
            trace=trace,
        ),
    )
    dt = torch.cos(pde._phase(t, x, detach=False))
    torch.testing.assert_close(
        dt + 0.5 * trace + nonlinearity,
        torch.zeros_like(value),
    )

    terminal = pde.terminal(x)
    gradient = torch.autograd.grad(terminal.sum(), x)[0]
    torch.testing.assert_close(terminal, oracle.exact_u(spec.T, x))
    torch.testing.assert_close(gradient, pde.terminal_grad(x))


def test_custom_pde_solve_and_plot_scripts(tmp_path, capsys):
    run_dir = tmp_path / "run"
    assert (
        solve_main(
            [
                "--output",
                str(run_dir),
                "--device",
                "cpu",
                "--dtype",
                "float64",
                "--grid-steps",
                "2",
                "--train-steps",
                "1",
                "--global-batch-size",
                "2",
                "--device-batch-size",
                "1",
                "--validation-paths",
                "2",
                "--validation-device-batch-size",
                "1",
                "--validation-frequency",
                "1",
                "--checkpoint-frequency",
                "1",
                "--hidden-layers",
                "1",
                "--width",
                "4",
            ]
        )
        == 0
    )
    captured = capsys.readouterr()
    assert "[run] steps=1 device=cpu dtype=float64" in captured.err
    assert "[train] step=1/1" in captured.err
    assert "[validation:periodic] step=1/1" in captured.err
    assert "[validation:final] step=1/1" in captured.err
    assert str(run_dir / "problem_spec.json") in captured.out
    for name in (
        "final_checkpoint.pt",
        "final_metrics.json",
        "history.jsonl",
        "problem.json",
        "problem_spec.json",
    ):
        assert (run_dir / name).is_file()

    diagnostics = plot_diagnostics(run_dir, formats=("png",))
    assert diagnostics["problem_id"] == "custom_pde"
    assert diagnostics["train_record_count"] == 1
    assert "val/RelRMSE_u" in diagnostics["relative_error_fields"]
    for name in diagnostics["generated_files"]:
        assert (run_dir / "figures" / name).is_file()

    slice_manifest = plot_solution_slice(
        run_dir,
        points=11,
        formats=("png",),
    )
    assert slice_manifest["problem_fingerprint"] == diagnostics["problem_fingerprint"]
    assert slice_manifest["slice"]["times"] == [0.0, 0.5, 1.0]
    csv_path = run_dir / "figures" / "solution_slice.csv"
    with csv_path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 33
    assert json.loads(
        (run_dir / "figures" / "solution_slice_manifest.json").read_text()
    )["input_sha256"]["checkpoint"]
